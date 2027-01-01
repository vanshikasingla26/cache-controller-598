// 2Q (Johnson and Shasha) whose two parameters can change while it runs, to test in-place tuning on a third policy.
//
// A1in: FIFO of first-time blocks, Kin x cache. A1out: ghost FIFO of IDs evicted from A1in, Kout x cache entries.
// Am: LRU of blocks hit again after leaving A1in (a hit in A1out brings the block back into Am). A hit in A1in does
// not move the block. Eviction: from A1in while it holds more than Kin x cache, otherwise from Am.
// Modes (unit-size blocks):
//   --static kin kout         fixed parameters (the paper's defaults are 0.25 and 0.5)
//   --shadows [--alpha a --margin m --rate r]
//                             in-place tuning over a 6 x 3 grid (Kin 0.01..0.6, Kout 0.25, 0.5, 1.0) from miniature
//                             shadows on a hash sample, the live cache moves to the best at each window end
// Output: plan (kin,kout per window), hr per window, time_s, req.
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

enum { A1IN = 0, AM = 1 };
typedef struct { uint64_t id; int32_t prev, next; uint8_t q; } node_t;
typedef struct { int32_t head, tail; int64_t len; } list_t;
typedef struct {
  uint64_t cap; double kin, kout; node_t *nd; int32_t free_head; list_t L[2]; map_t idx;
  uint64_t *ghost; uint64_t gslots, ghead, gn; map_t gidx;  // A1out ring, sized for Kout up to 1.0
} q2_t;

static void l_push(q2_t *c, int q, int32_t i) {
  node_t *n = &c->nd[i]; n->q = q; n->prev = -1; n->next = c->L[q].head;
  if (c->L[q].head >= 0) c->nd[c->L[q].head].prev = i; else c->L[q].tail = i;
  c->L[q].head = i; c->L[q].len++;
}
static void l_unlink(q2_t *c, int32_t i) {
  node_t *n = &c->nd[i]; int q = n->q;
  if (n->prev >= 0) c->nd[n->prev].next = n->next; else c->L[q].head = n->next;
  if (n->next >= 0) c->nd[n->next].prev = n->prev; else c->L[q].tail = n->prev;
  c->L[q].len--;
}
static void q2_init(q2_t *c, uint64_t cap, double kin, double kout) {
  memset(c, 0, sizeof *c);
  if (cap < 2) cap = 2;
  c->cap = cap; c->kin = kin; c->kout = kout;
  c->nd = malloc(sizeof(node_t) * (cap + 2));
  for (uint64_t i = 0; i < cap + 2; i++) c->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  c->L[0] = c->L[1] = (list_t){-1, -1, 0};
  map_init(&c->idx, cap);
  c->gslots = cap + 1; c->ghost = calloc(c->gslots, 8);
  map_init(&c->gidx, cap);
}
static void ghost_pop(q2_t *c) {
  uint64_t slot = (c->ghead + c->gslots - c->gn) % c->gslots, old = c->ghost[slot];
  if (map_get(&c->gidx, old) == (int32_t)slot) map_put(&c->gidx, old, -1);
  c->gn--;
}
static void ghost_add(q2_t *c, uint64_t id) {
  uint64_t gmax = (uint64_t)(c->kout * c->cap); if (gmax < 1) gmax = 1; if (gmax >= c->gslots) gmax = c->gslots - 1;
  while (c->gn >= gmax) ghost_pop(c);
  c->ghost[c->ghead] = id; map_put(&c->gidx, id, (int32_t)c->ghead);
  c->ghead = (c->ghead + 1) % c->gslots; c->gn++;
}
static void drop(q2_t *c, int32_t i) { map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; }
static void reclaim(q2_t *c) {  // free one slot
  uint64_t kin = (uint64_t)(c->kin * c->cap); if (kin < 1) kin = 1;
  if ((uint64_t)c->L[A1IN].len > kin || c->L[AM].len == 0) {
    int32_t i = c->L[A1IN].tail; l_unlink(c, i); ghost_add(c, c->nd[i].id); drop(c, i);
  } else {
    int32_t i = c->L[AM].tail; l_unlink(c, i); drop(c, i);
  }
}
static int q2_get(q2_t *c, uint64_t id) {
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) {
    if (c->nd[i].q == AM) { l_unlink(c, i); l_push(c, AM, i); }
    return 1;
  }
  int in_ghost = map_get(&c->gidx, id) >= 0;
  if (in_ghost) map_put(&c->gidx, id, -1);
  while ((uint64_t)(c->L[0].len + c->L[1].len) >= c->cap) reclaim(c);
  i = c->free_head; c->free_head = c->nd[i].next;
  c->nd[i].id = id; l_push(c, in_ghost ? AM : A1IN, i); map_put(&c->idx, id, i);
  return 0;
}
static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

int main(int argc, char **argv) {
  const char *trace = NULL;
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double kin0 = 0.25, kout0 = 0.5, rate = 0.05, alpha = 0.3, margin = 0.0;
  int shadows = 0, static_all = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { kin0 = atof(argv[++i]); kout0 = atof(argv[++i]); }
    else if (!strcmp(argv[i], "--shadows")) shadows = 1;
    else if (!strcmp(argv[i], "--static-all")) static_all = 1;
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N (--static kin kout | --shadows)\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = 0; uint64_t *ids = malloc(8 * window * nwin);
  request_t *req = new_request();
  while (n < window * nwin && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);
  nwin = n / window;

  enum { NS = 18 };
  const double KI[6] = {0.01, 0.05, 0.1, 0.25, 0.4, 0.6}, KO[3] = {0.25, 0.5, 1.0};
  double SI[NS], SO[NS];
  for (int a = 0; a < 6; a++) for (int b = 0; b < 3; b++) { SI[a * 3 + b] = KI[a]; SO[a * 3 + b] = KO[b]; }
  int cur = 3 * 3 + 1;  // (0.25, 0.5)
  if (static_all) {  // every grid setting as a fixed 2Q, one pass; prints hr_<kin>,<kout> per window
    q2_t *cs = malloc(sizeof(q2_t) * NS);
    for (int k = 0; k < NS; k++) q2_init(&cs[k], cap, SI[k], SO[k]);
    double *hw = calloc(NS * nwin, sizeof(double));
    for (int64_t w = 0; w < nwin; w++) {
      int64_t hk[NS] = {0};
      for (int64_t i = w * window; i < (w + 1) * window; i++) for (int k = 0; k < NS; k++) hk[k] += q2_get(&cs[k], ids[i]);
      for (int k = 0; k < NS; k++) hw[k * nwin + w] = (double)hk[k] / window;
    }
    for (int k = 0; k < NS; k++) { printf("hr_%g,%g", SI[k], SO[k]); for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hw[k * nwin + w]); printf("\n"); }
    return 0;
  }
  q2_t live; q2_init(&live, cap, kin0, kout0);
  q2_t *sh = malloc(sizeof(q2_t) * NS); double sm[NS] = {0};
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  if (shadows) for (int k = 0; k < NS; k++) q2_init(&sh[k], mcap, SI[k], SO[k]);
  double *hr = calloc(nwin, sizeof(double)); int *plan = calloc(nwin, sizeof(int));
  struct timespec a0, a1; clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, shh[NS] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += q2_get(&live, ids[i]);
      if (shadows && sampled(ids[i], rate)) { ns++; for (int k = 0; k < NS; k++) shh[k] += q2_get(&sh[k], ids[i]); }
    }
    hr[w] = (double)h / window;
    if (shadows && ns) {
      int best = cur;
      for (int k = 0; k < NS; k++) { double r = (double)shh[k] / ns; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
      for (int k = 0; k < NS; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.kin = SI[cur]; live.kout = SO[cur]; }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%g,%g", w ? '>' : ' ', shadows ? SI[plan[w]] : kin0, shadows ? SO[plan[w]] : kout0);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\ntime_s %.4f\nreq %ld\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
