// S3-FIFO with an admission filter, both tuned in place from shadows.
//
// Many blocks in these traces are read once and push useful blocks out on their way through the small queue. An
// admission filter keeps some of them out: a block missing for the first time is admitted only with probability p
// (decided by a hash of its ID, so the same block is always treated the same way); otherwise its ID goes into a
// history FIFO of h x cache IDs, and if it is requested again while still there it is admitted. p = 1 is plain
// S3-FIFO. A filtered request is a miss either way.
// Cache: S3-FIFO with libCacheSim's behaviour (as adaptive_s3fifo --compat 7).
// Modes (unit-size blocks):
//   --static s t p h              fixed S3-FIFO setting and admission setting
//   --tune [--grid g] [--alpha a --margin m --rate r]
//        grid "s3":    the 15 S3-FIFO settings, no filter (= adaptive_s3fifo --wide --compat 7)
//        grid "admit": the 15 S3-FIFO settings x 4 admission settings (p, h) in {(1,-), (0,1), (0,4), (0.1,1)} = 60 shadows
//        grid "aonly": S3-FIFO (0.1, 2) x the 4 admission settings (tune only the filter)
// Output: plan, hr per window, admitted share, time_s, req.
#include <libCacheSim.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { uint64_t *key; int32_t *val; uint8_t *used; uint64_t mask, n, tomb; } map_t;
static inline uint64_t hh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
static void map_init(map_t *m, uint64_t cap) {
  uint64_t c = 64;
  while (c < cap * 2) c <<= 1;
  m->key = calloc(c, 8); m->val = calloc(c, 4); m->used = calloc(c, 1); m->mask = c - 1; m->n = m->tomb = 0;
}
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
  free(m->key); free(m->val); free(m->used); *m = n2;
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

typedef struct { uint64_t *g; uint64_t slots, head, n; map_t idx; } ring_t;  // FIFO of IDs without duplicates
static void ring_init(ring_t *r, uint64_t slots) { if (slots < 2) slots = 2; r->slots = slots; r->g = calloc(slots, 8); r->head = r->n = 0; map_init(&r->idx, slots); }
static void ring_add(ring_t *r, uint64_t id, uint64_t max) {
  if (map_get(&r->idx, id) >= 0) return;
  if (max >= r->slots) max = r->slots - 1; if (max < 1) max = 1;
  while (r->n >= max) {
    uint64_t slot = (r->head + r->slots - r->n) % r->slots, old = r->g[slot];
    if (map_get(&r->idx, old) == (int32_t)slot) map_put(&r->idx, old, -1);
    r->n--;
  }
  r->g[r->head] = id; map_put(&r->idx, id, (int32_t)r->head); r->head = (r->head + 1) % r->slots; r->n++;
}
static int ring_take(ring_t *r, uint64_t id) { if (map_get(&r->idx, id) >= 0) { map_put(&r->idx, id, -1); return 1; } return 0; }

typedef struct { uint64_t id; int32_t prev, next; uint8_t freq, q; } node_t;
typedef struct { int32_t head, tail; int64_t len; } queue_t;
typedef struct {
  uint64_t cap; double s; int t; int has_evicted; double p, h;
  node_t *nd; int32_t free_head; queue_t Q[2]; map_t idx; ring_t ghost, hist;
  uint64_t admitted, filtered;
} s3_t;
static void q_push(s3_t *c, int q, int32_t i) {
  node_t *n = &c->nd[i]; n->q = q; n->prev = -1; n->next = c->Q[q].head;
  if (c->Q[q].head >= 0) c->nd[c->Q[q].head].prev = i; else c->Q[q].tail = i;
  c->Q[q].head = i; c->Q[q].len++;
}
static void q_unlink(s3_t *c, int32_t i) {
  node_t *n = &c->nd[i]; int q = n->q;
  if (n->prev >= 0) c->nd[n->prev].next = n->next; else c->Q[q].head = n->next;
  if (n->next >= 0) c->nd[n->next].prev = n->prev; else c->Q[q].tail = n->prev;
  c->Q[q].len--;
}
static void s3_init(s3_t *c, uint64_t cap, double s, int t, double p, double h) {
  memset(c, 0, sizeof *c);
  if (cap < 2) cap = 2;
  c->cap = cap; c->s = s; c->t = t; c->p = p; c->h = h;
  c->nd = malloc(sizeof(node_t) * (cap + 2));
  for (uint64_t i = 0; i < cap + 2; i++) c->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  c->Q[0] = c->Q[1] = (queue_t){-1, -1, 0};
  map_init(&c->idx, cap);
  ring_init(&c->ghost, (uint64_t)(cap * 0.9) + 1);
  ring_init(&c->hist, 4 * cap + 1);  // sized for h up to 4
}
static void evict_one(s3_t *c) {
  c->has_evicted = 1;
  uint64_t small_cap = (uint64_t)(c->s * c->cap);
  if ((uint64_t)c->Q[1].len > c->cap - small_cap || c->Q[0].len == 0) {
    for (;;) {
      int32_t i = c->Q[1].tail; q_unlink(c, i);
      if (c->nd[i].freq > 0) { c->nd[i].freq--; q_push(c, 1, i); continue; }
      map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; return;
    }
  }
  while (c->Q[0].len > 0) {
    int32_t i = c->Q[0].tail; q_unlink(c, i);
    if (c->nd[i].freq >= c->t) { c->nd[i].freq = 0; q_push(c, 1, i); continue; }
    ring_add(&c->ghost, c->nd[i].id, (uint64_t)(c->cap * 0.9));
    map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; return;
  }
}
static inline int admit_hash(uint64_t id, double p) {
  if (p >= 1.0) return 1;
  if (p <= 0.0) return 0;
  return (hh(id ^ 0x5bd1e995ULL) % 10000ULL) < (uint64_t)(p * 10000);
}
static int s3_get(s3_t *c, uint64_t id) {
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) { if (c->nd[i].freq < 3) c->nd[i].freq++; return 1; }
  int in_ghost = ring_take(&c->ghost, id);
  if (!in_ghost && c->p < 1.0) {  // admission filter (blocks returning from the ghost always come back)
    int seen = ring_take(&c->hist, id);
    if (!seen && !admit_hash(id, c->p)) { ring_add(&c->hist, id, (uint64_t)(c->h * c->cap)); c->filtered++; return 0; }
  }
  c->admitted++;
  while ((uint64_t)(c->Q[0].len + c->Q[1].len) >= c->cap) evict_one(c);
  i = c->free_head; c->free_head = c->nd[i].next;
  c->nd[i].id = id; c->nd[i].freq = 0;
  if (in_ghost) q_push(c, 1, i);
  else if (!c->has_evicted && (uint64_t)c->Q[0].len >= (uint64_t)(c->s * c->cap)) q_push(c, 1, i);
  else q_push(c, 0, i);
  map_put(&c->idx, id, i);
  return 0;
}
static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

int main(int argc, char **argv) {
  const char *trace = NULL, *grid = "admit";
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double rate = 0.05, alpha = 0.3, margin = 0.0, s0 = 0.1, p0 = 1.0, h0 = 1.0;
  int t0 = 2, tune = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { s0 = atof(argv[++i]); t0 = atoi(argv[++i]); p0 = atof(argv[++i]); h0 = atof(argv[++i]); }
    else if (!strcmp(argv[i], "--tune")) tune = 1;
    else if (!strcmp(argv[i], "--grid")) grid = argv[++i];
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N (--static s t p h | --tune [--grid s3|admit|aonly])\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = 0; uint64_t *ids = malloc(8 * window * nwin);
  request_t *req = new_request();
  while (n < window * nwin && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);
  nwin = n / window;

  enum { NKMAX = 60 };
  double KS[NKMAX], KP[NKMAX], KH[NKMAX]; int KT[NKMAX]; int nk = 0;
  const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
  const double ap[4] = {1.0, 0.0, 0.0, 0.1}, ah[4] = {1.0, 1.0, 4.0, 1.0};
  int na = !strcmp(grid, "s3") ? 1 : 4;
  if (!strcmp(grid, "aonly")) { for (int x = 0; x < 4; x++) { KS[nk] = 0.1; KT[nk] = 2; KP[nk] = ap[x]; KH[nk] = ah[x]; nk++; } }
  else for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) for (int x = 0; x < na; x++) { KS[nk] = sv[a]; KT[nk] = b; KP[nk] = ap[x]; KH[nk] = ah[x]; nk++; }
  int cur = 0;
  for (int k = 0; k < nk; k++) if (fabs(KS[k] - 0.1) < 1e-9 && KT[k] == 2 && KP[k] >= 1.0) { cur = k; break; }

  s3_t live; s3_init(&live, cap, tune ? KS[cur] : s0, tune ? KT[cur] : t0, tune ? KP[cur] : p0, tune ? KH[cur] : h0);
  s3_t *sh = malloc(sizeof(s3_t) * NKMAX); double sm[NKMAX] = {0};
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  if (tune) for (int k = 0; k < nk; k++) s3_init(&sh[k], mcap, KS[k], KT[k], KP[k], KH[k]);
  double *hr = calloc(nwin, sizeof(double)); int *plan = calloc(nwin, sizeof(int));
  struct timespec a0, a1; clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, shh[NKMAX] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += s3_get(&live, ids[i]);
      if (tune && sampled(ids[i], rate)) { ns++; for (int k = 0; k < nk; k++) shh[k] += s3_get(&sh[k], ids[i]); }
    }
    hr[w] = (double)h / window;
    if (tune && ns) {
      int best = cur;
      for (int k = 0; k < nk; k++) { double r = (double)shh[k] / ns; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
      for (int k = 0; k < nk; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = KS[cur]; live.t = KT[cur]; live.p = KP[cur]; live.h = KH[cur]; }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) {
    if (tune) printf("%c%g,%d,%g,%g", w ? '>' : ' ', KS[plan[w]], KT[plan[w]], KP[plan[w]], KH[plan[w]]);
    else printf("%c%g,%d,%g,%g", w ? '>' : ' ', s0, t0, p0, h0);
  }
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\nadmitted_share %.4f\ntime_s %.4f\nreq %ld\n", (double)live.admitted / (live.admitted + live.filtered + 1e-9),
         (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
