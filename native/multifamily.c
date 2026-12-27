// In-place tuning within a policy family, plus rare family switches with the cache contents carried over.
//
// Three families, each with parameters that can change while it runs (unit-size blocks):
//   S3-FIFO (libCacheSim-compatible, as adaptive_s3fifo --compat 7): 15 settings, s in {0.01,0.05,0.1,0.2,0.4} x t in {1,2,3}
//   2Q (matches libCacheSim's TwoQ):                                 18 settings, Kin in {0.01,..,0.6} x Kout in {0.25,0.5,1}
//   W-TinyLFU (our own, as adaptive_wtinylfu):                        9 settings, window in {0.005,..,0.8}
// All 42 settings run as miniature shadows on one hash sample (5% by default). At each window end the smoothed shadow
// hit rates (EWMA weight a) give each family's best setting. The live cache moves to its own family's best setting in
// place, and changes family only as the switch policy allows:
//   --switch never            in-place tuning only (S3-FIFO stays S3-FIFO; equals adaptive_s3fifo --wide --compat 7)
//   --switch commit K         one decision at the end of window K: move to the family whose best setting leads
//   --switch margin m         at any window end, if another family's best leads the current family's best by > m points
//   --switch persist m        as margin, but the lead must hold at two consecutive window ends
// A family switch builds the new family's cache with its best setting and fills it with the old cache's blocks, least
// valuable first (so the most valuable end up best placed); these inserts are not counted as requests.
// Output: plan (family:setting per window), hr per window, switches, time_s, req.
#include <libCacheSim.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { uint64_t *key; int32_t *val; uint8_t *used; uint64_t mask, n, tomb; } map_t;
static inline uint64_t hh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
static inline uint64_t hh2(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
static void map_init(map_t *m, uint64_t cap) {
  uint64_t c = 64;
  while (c < cap * 2) c <<= 1;
  m->key = calloc(c, 8); m->val = calloc(c, 4); m->used = calloc(c, 1); m->mask = c - 1; m->n = m->tomb = 0;
}
static void map_free(map_t *m) { free(m->key); free(m->val); free(m->used); }
static int32_t map_get(map_t *m, uint64_t k) {
  for (uint64_t i = hh(k) & m->mask; m->used[i]; i = (i + 1) & m->mask)
    if (m->key[i] == k) return m->val[i];
  return -1;
}
static void map_rehash(map_t *m) {
  map_t n2; uint64_t c = m->mask + 1;
  if ((m->n + 1) * 2 > c) c <<= 1;
  n2.key = calloc(c, 8); n2.val = calloc(c, 4); n2.used = calloc(c, 1); n2.mask = c - 1; n2.n = n2.tomb = 0;
  for (uint64_t i = 0; i <= m->mask; i++)
    if (m->used[i] && m->val[i] >= 0) {
      uint64_t j = hh(m->key[i]) & n2.mask;
      while (n2.used[j]) j = (j + 1) & n2.mask;
      n2.used[j] = 1; n2.key[j] = m->key[i]; n2.val[j] = m->val[i]; n2.n++;
    }
  map_free(m); *m = n2;
}
static void map_put(map_t *m, uint64_t k, int32_t v) {
  uint64_t i = hh(k) & m->mask;
  for (; m->used[i]; i = (i + 1) & m->mask)
    if (m->key[i] == k) {
      if (v < 0 && m->val[i] >= 0) { m->n--; m->tomb++; }
      if (v >= 0 && m->val[i] < 0) { m->n++; m->tomb--; }
      m->val[i] = v; return;
    }
  if (v < 0) return;
  m->used[i] = 1; m->key[i] = k; m->val[i] = v; m->n++;
  if ((m->n + m->tomb + 1) * 2 > m->mask + 1) map_rehash(m);
}

// ---- shared node pool and doubly linked lists ----
typedef struct { uint64_t id; int32_t prev, next; uint8_t q, freq; } node_t;
typedef struct { int32_t head, tail; int64_t len; } list_t;
typedef struct { node_t *nd; int32_t free_head; list_t L[3]; map_t idx; uint64_t cap; } pool_t;
static void pool_init(pool_t *p, uint64_t cap) {
  p->cap = cap; p->nd = malloc(sizeof(node_t) * (cap + 2));
  for (uint64_t i = 0; i < cap + 2; i++) p->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  p->free_head = 0;
  for (int q = 0; q < 3; q++) p->L[q] = (list_t){-1, -1, 0};
  map_init(&p->idx, cap);
}
static void pool_free(pool_t *p) { free(p->nd); map_free(&p->idx); }
static void l_push(pool_t *p, int q, int32_t i) {
  node_t *n = &p->nd[i]; n->q = q; n->prev = -1; n->next = p->L[q].head;
  if (p->L[q].head >= 0) p->nd[p->L[q].head].prev = i; else p->L[q].tail = i;
  p->L[q].head = i; p->L[q].len++;
}
static void l_unlink(pool_t *p, int32_t i) {
  node_t *n = &p->nd[i]; int q = n->q;
  if (n->prev >= 0) p->nd[n->prev].next = n->next; else p->L[q].head = n->next;
  if (n->next >= 0) p->nd[n->next].prev = n->prev; else p->L[q].tail = n->prev;
  p->L[q].len--;
}
static int32_t p_alloc(pool_t *p, uint64_t id) {
  int32_t i = p->free_head; p->free_head = p->nd[i].next;
  p->nd[i].id = id; p->nd[i].freq = 0; map_put(&p->idx, id, i); return i;
}
static void p_drop(pool_t *p, int32_t i) { map_put(&p->idx, p->nd[i].id, -1); p->nd[i].next = p->free_head; p->free_head = i; }
static int64_t p_len(pool_t *p) { return p->L[0].len + p->L[1].len + p->L[2].len; }

// ---- ghost FIFO of IDs ----
typedef struct { uint64_t *g; uint64_t slots, head, n; map_t idx; } ghost_t;
static void ghost_init(ghost_t *g, uint64_t slots) { if (slots < 2) slots = 2; g->slots = slots; g->g = calloc(slots, 8); g->head = g->n = 0; map_init(&g->idx, slots); }
static void ghost_free(ghost_t *g) { free(g->g); map_free(&g->idx); }
static void ghost_pop(ghost_t *g) {
  uint64_t slot = (g->head + g->slots - g->n) % g->slots, old = g->g[slot];
  if (map_get(&g->idx, old) == (int32_t)slot) map_put(&g->idx, old, -1);
  g->n--;
}
static void ghost_add(ghost_t *g, uint64_t id, uint64_t max) {  // no duplicates
  if (map_get(&g->idx, id) >= 0) return;
  if (max >= g->slots) max = g->slots - 1; if (max < 1) max = 1;
  while (g->n >= max) ghost_pop(g);
  g->g[g->head] = id; map_put(&g->idx, id, (int32_t)g->head); g->head = (g->head + 1) % g->slots; g->n++;
}
static int ghost_take(ghost_t *g, uint64_t id) { if (map_get(&g->idx, id) >= 0) { map_put(&g->idx, id, -1); return 1; } return 0; }

// ---- the three families on one struct ----
enum { F_S3 = 0, F_2Q = 1, F_WT = 2 };
typedef struct {
  int fam; pool_t p; ghost_t gh; double a, b; int has_evicted;   // S3: a = s, b = t; 2Q: a = Kin, b = Kout; WT: a = window
  uint8_t *cm; uint64_t cmw, adds;                               // W-TinyLFU sketch
} cache_s;

static void c_init(cache_s *c, int fam, uint64_t cap, double a, double b) {
  memset(c, 0, sizeof *c);
  if (cap < 2) cap = 2;
  c->fam = fam; c->a = a; c->b = b;
  pool_init(&c->p, cap);
  if (fam == F_S3) ghost_init(&c->gh, (uint64_t)(cap * 0.9) + 1);
  if (fam == F_2Q) ghost_init(&c->gh, cap + 1);
  if (fam == F_WT) { c->cmw = 16; while (c->cmw < cap) c->cmw <<= 1; c->cm = calloc(4 * c->cmw, 1); }
}
static void c_free(cache_s *c) { pool_free(&c->p); if (c->fam != F_WT) ghost_free(&c->gh); else free(c->cm); }

// S3-FIFO: L[0] small, L[1] main
static void s3_evict(cache_s *c) {
  pool_t *p = &c->p; c->has_evicted = 1;
  uint64_t small_cap = (uint64_t)(c->a * p->cap);
  if ((uint64_t)p->L[1].len > p->cap - small_cap || p->L[0].len == 0) {
    for (;;) {
      int32_t i = p->L[1].tail; l_unlink(p, i);
      if (p->nd[i].freq > 0) { p->nd[i].freq--; l_push(p, 1, i); continue; }
      p_drop(p, i); return;
    }
  }
  while (p->L[0].len > 0) {
    int32_t i = p->L[0].tail; l_unlink(p, i);
    if (p->nd[i].freq >= (int)c->b) { p->nd[i].freq = 0; l_push(p, 1, i); continue; }
    ghost_add(&c->gh, p->nd[i].id, (uint64_t)(p->cap * 0.9)); p_drop(p, i); return;
  }
}
static int s3_get(cache_s *c, uint64_t id) {
  pool_t *p = &c->p; int32_t i = map_get(&p->idx, id);
  if (i >= 0) { if (p->nd[i].freq < 3) p->nd[i].freq++; return 1; }
  while ((uint64_t)p_len(p) >= p->cap) s3_evict(c);
  i = p_alloc(p, id);
  if (ghost_take(&c->gh, id)) l_push(p, 1, i);
  else if (!c->has_evicted && (uint64_t)p->L[0].len >= (uint64_t)(c->a * p->cap)) l_push(p, 1, i);
  else l_push(p, 0, i);
  return 0;
}
// 2Q: L[0] A1in, L[1] Am
static int q2_get(cache_s *c, uint64_t id) {
  pool_t *p = &c->p; int32_t i = map_get(&p->idx, id);
  if (i >= 0) { if (p->nd[i].q == 1) { l_unlink(p, i); l_push(p, 1, i); } return 1; }
  int g = ghost_take(&c->gh, id);
  while ((uint64_t)p_len(p) >= p->cap) {
    uint64_t kin = (uint64_t)(c->a * p->cap); if (kin < 1) kin = 1;
    if ((uint64_t)p->L[0].len > kin || p->L[1].len == 0) {
      int32_t j = p->L[0].tail; l_unlink(p, j); ghost_add(&c->gh, p->nd[j].id, (uint64_t)(c->b * p->cap)); p_drop(p, j);
    } else { int32_t j = p->L[1].tail; l_unlink(p, j); p_drop(p, j); }
  }
  i = p_alloc(p, id); l_push(p, g ? 1 : 0, i);
  return 0;
}
// W-TinyLFU: L[0] window, L[1] probation, L[2] protected
static inline uint64_t cm_i(cache_s *c, uint64_t id, int r) { return r * c->cmw + (hh2(id + 0x9E3779B97F4A7C15ULL * (r + 1)) & (c->cmw - 1)); }
static int cm_est(cache_s *c, uint64_t id) { int m = 15; for (int r = 0; r < 4; r++) { int v = c->cm[cm_i(c, id, r)]; if (v < m) m = v; } return m; }
static void cm_add(cache_s *c, uint64_t id) {
  int m = cm_est(c, id);
  for (int r = 0; r < 4; r++) { uint8_t *q = &c->cm[cm_i(c, id, r)]; if (*q == m && *q < 15) (*q)++; }
  if (++c->adds >= 10 * c->p.cap) { for (uint64_t i = 0; i < 4 * c->cmw; i++) c->cm[i] >>= 1; c->adds /= 2; }
}
static void wt_balance(cache_s *c) {
  pool_t *p = &c->p;
  uint64_t wcap = (uint64_t)llround(c->a * p->cap); if (wcap < 1) wcap = 1; if (wcap >= p->cap) wcap = p->cap - 1;
  uint64_t mcap = p->cap - wcap, pcap = (uint64_t)(0.8 * mcap);
  while ((uint64_t)p->L[0].len > wcap) {
    int32_t cand = p->L[0].tail; l_unlink(p, cand);
    if ((uint64_t)(p->L[1].len + p->L[2].len) < mcap) { l_push(p, 1, cand); continue; }
    int32_t vic = p->L[1].len ? p->L[1].tail : p->L[2].tail;
    if (cm_est(c, p->nd[cand].id) > cm_est(c, p->nd[vic].id)) { l_unlink(p, vic); p_drop(p, vic); l_push(p, 1, cand); }
    else p_drop(p, cand);
  }
  while ((uint64_t)(p->L[1].len + p->L[2].len) > mcap) { int32_t v = p->L[1].len ? p->L[1].tail : p->L[2].tail; l_unlink(p, v); p_drop(p, v); }
  while ((uint64_t)p->L[2].len > pcap) { int32_t d = p->L[2].tail; l_unlink(p, d); l_push(p, 1, d); }
}
static int wt_get(cache_s *c, uint64_t id) {
  pool_t *p = &c->p; cm_add(c, id);
  int32_t i = map_get(&p->idx, id);
  if (i >= 0) { int q = p->nd[i].q; l_unlink(p, i); l_push(p, q == 0 ? 0 : 2, i); if (q == 1) wt_balance(c); return 1; }
  i = p_alloc(p, id); l_push(p, 0, i); wt_balance(c);
  return 0;
}
static int c_get(cache_s *c, uint64_t id) { return c->fam == F_S3 ? s3_get(c, id) : c->fam == F_2Q ? q2_get(c, id) : wt_get(c, id); }
static void c_set(cache_s *c, double a, double b) { c->a = a; c->b = b; if (c->fam == F_WT) wt_balance(c); }
// blocks in the cache, least valuable first: the queues each family evicts from, tail (oldest) to head
static int64_t c_dump(cache_s *c, uint64_t *out) {
  pool_t *p = &c->p; int64_t n = 0;
  int order[3]; int no;
  if (c->fam == F_S3) { order[0] = 0; order[1] = 1; no = 2; }        // small, then main
  else if (c->fam == F_2Q) { order[0] = 0; order[1] = 1; no = 2; }   // A1in, then Am
  else { order[0] = 0; order[1] = 1; order[2] = 2; no = 3; }         // window, probation, protected
  for (int k = 0; k < no; k++)
    for (int32_t i = p->L[order[k]].tail; i >= 0; i = p->nd[i].prev) out[n++] = p->nd[i].id;
  return n;
}

static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

int main(int argc, char **argv) {
  const char *trace = NULL;
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double rate = 0.05, alpha = 0.3, smargin = 0.0, fmargin = 1.0;
  int policy = 0, commitK = 2;  // 0 never, 1 commit, 2 margin, 3 persist
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--switch")) {
      const char *m = argv[++i];
      if (!strcmp(m, "never")) policy = 0;
      else if (!strcmp(m, "commit")) { policy = 1; commitK = atoi(argv[++i]); }
      else if (!strcmp(m, "margin")) { policy = 2; fmargin = atof(argv[++i]); }
      else if (!strcmp(m, "persist")) { policy = 3; fmargin = atof(argv[++i]); }
    }
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N [--switch never|commit K|margin m|persist m]\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = 0; uint64_t *ids = malloc(8 * window * nwin);
  request_t *req = new_request();
  while (n < window * nwin && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);
  nwin = n / window;

  // the 42 settings
  enum { NK = 42 };
  int FK[NK]; double AK[NK], BK[NK]; int nk = 0;
  const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
  for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) { FK[nk] = F_S3; AK[nk] = sv[a]; BK[nk] = b; nk++; }
  const double ki[6] = {0.01, 0.05, 0.1, 0.25, 0.4, 0.6}, ko[3] = {0.25, 0.5, 1.0};
  for (int a = 0; a < 6; a++) for (int b = 0; b < 3; b++) { FK[nk] = F_2Q; AK[nk] = ki[a]; BK[nk] = ko[b]; nk++; }
  const double wv[9] = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8};
  for (int a = 0; a < 9; a++) { FK[nk] = F_WT; AK[nk] = wv[a]; BK[nk] = 0; nk++; }
  const char *FN[3] = {"S3", "2Q", "WT"};

  int cur = 7;  // S3-FIFO (0.1, 2)
  cache_s live; c_init(&live, F_S3, cap, AK[cur], BK[cur]);
  cache_s *sh = malloc(sizeof(cache_s) * NK);
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  for (int k = 0; k < NK; k++) c_init(&sh[k], FK[k], mcap, AK[k], BK[k]);
  double sm[NK] = {0};
  double *hr = calloc(nwin, sizeof(double)); int *plan = calloc(nwin, sizeof(int));
  uint64_t *dump = malloc(8 * (cap + 2));
  int switches = 0, lead_prev = -1;
  struct timespec a0, a1; clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, shh[NK] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += c_get(&live, ids[i]);
      if (sampled(ids[i], rate)) { ns++; for (int k = 0; k < NK; k++) shh[k] += c_get(&sh[k], ids[i]); }
    }
    hr[w] = (double)h / window;
    if (!ns) continue;
    for (int k = 0; k < NK; k++) { double r = (double)shh[k] / ns; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
    int fb[3] = {-1, -1, -1};
    for (int k = 0; k < NK; k++) if (fb[FK[k]] < 0 || sm[k] > sm[fb[FK[k]]]) fb[FK[k]] = k;
    int f = live.fam, other = -1;
    for (int g = 0; g < 3; g++) if (g != f && (other < 0 || sm[fb[g]] > sm[fb[other]])) other = g;
    double lead = (sm[fb[other]] - sm[fb[f]]) * 100;
    int go = 0;
    if (policy == 1) go = (w + 1 == commitK) && lead > 0;
    else if (policy == 2) go = lead > fmargin;
    else if (policy == 3) { go = lead > fmargin && lead_prev == other; }
    lead_prev = lead > fmargin ? other : -1;
    if (go) {  // family switch with the contents carried over
      int64_t m = c_dump(&live, dump);
      cache_s nc; c_init(&nc, other, cap, AK[fb[other]], BK[fb[other]]);
      for (int64_t j = 0; j < m; j++) c_get(&nc, dump[j]);
      c_free(&live); live = nc; cur = fb[other]; switches++; lead_prev = -1;
    } else if ((sm[fb[f]] - sm[cur]) * 100 > smargin) {  // in-place move within the family
      cur = fb[f]; c_set(&live, AK[cur], BK[cur]);
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%s:%g,%g", w ? '>' : ' ', FN[FK[plan[w]]], AK[plan[w]], BK[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\nswitches %d\ntime_s %.4f\nreq %ld\n", switches, (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
