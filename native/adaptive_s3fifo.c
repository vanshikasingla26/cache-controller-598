// S3-FIFO whose two parameters are re-tuned in place, window by window, from sampled shadows.
//
// Switching between whole policies pays a warm-up cost (gap_decomposition.py: up to 2 points of ARC's misses at a
// 10% cache). Within S3-FIFO the two settings that matter, the small-queue share s and the move-to-main threshold t,
// can be changed on the running cache without rebuilding it: a new s only changes which queue the next eviction
// takes from, a new t only changes the next promotion test. This program runs that idea:
//   - one S3-FIFO (small FIFO, main FIFO with reinsertion, ghost FIFO of evicted small-queue IDs, frequencies 0-3),
//     written here so that s and t can change while it runs;
//   - 8 miniature shadows, one per (s, t) setting of the study, on the 5% hash sample;
//   - at the end of each window the shadows' hit rates are smoothed (EWMA, weight a) and the cache takes the setting
//     with the best smoothed rate if it leads the current one by more than the margin (points).
// --static runs the same S3-FIFO with fixed s and t (the baseline, so both sides use this implementation).
// Output: "plan s,t>s,t>...", "hr w1 w2 ...", "time_s X", "req N".
#include <libCacheSim.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  uint64_t *key; int32_t *val; uint8_t *used; uint64_t mask, n, tomb;
} map_t;  // open addressing, id -> node index (val < 0: deleted)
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
static void map_put(map_t *m, uint64_t k, int32_t v) {  // insert or overwrite (v < 0 deletes)
  uint64_t i = hh(k) & m->mask, tomb = UINT64_MAX;
  for (; m->used[i]; i = (i + 1) & m->mask) {
    if (m->key[i] == k) { if (v < 0 && m->val[i] >= 0) { m->n--; m->tomb++; } if (v >= 0 && m->val[i] < 0) { m->n++; m->tomb--; } m->val[i] = v; return; }
  }
  if (v < 0) return;
  m->used[i] = 1; m->key[i] = k; m->val[i] = v; m->n++;
  if ((m->n + m->tomb + 1) * 2 > m->mask + 1) map_rehash(m);
}

// node pool with doubly linked FIFO queues
typedef struct { uint64_t id; int32_t prev, next; uint8_t freq, q; } node_t;  // q: 0 small, 1 main
typedef struct { int32_t head, tail; int64_t len; } queue_t;
typedef struct {
  uint64_t cap; double s; int t;
  node_t *nd; int32_t free_head; queue_t Q[2];
  map_t idx;
  uint64_t *ghost; uint64_t gcap, ghead, gn; map_t gidx;  // ghost FIFO ring of IDs (value = ring slot)
} s3_t;

static void q_push(s3_t *c, int q, int32_t i) {  // at the head (newest)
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
static void s3_init(s3_t *c, uint64_t cap, double s, int t) {
  memset(c, 0, sizeof *c);
  c->cap = cap; c->s = s; c->t = t;
  c->nd = malloc(sizeof(node_t) * (cap + 2));
  for (uint64_t i = 0; i < cap + 2; i++) c->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  c->free_head = 0;
  c->Q[0] = c->Q[1] = (queue_t){-1, -1, 0};
  map_init(&c->idx, cap);
  c->gcap = cap > 1 ? cap : 1;  // ghost holds as many IDs as the cache
  c->ghost = calloc(c->gcap, 8); c->ghead = 0; c->gn = 0;
  map_init(&c->gidx, c->gcap);
}
static void ghost_add(s3_t *c, uint64_t id) {
  if (c->gn == c->gcap) {  // drop the oldest
    uint64_t old = c->ghost[(c->ghead + c->gcap - c->gn) % c->gcap];
    if (map_get(&c->gidx, old) == (int32_t)((c->ghead + c->gcap - c->gn) % c->gcap)) map_put(&c->gidx, old, -1);
    c->gn--;
  }
  c->ghost[c->ghead] = id; map_put(&c->gidx, id, (int32_t)c->ghead);
  c->ghead = (c->ghead + 1) % c->gcap; c->gn++;
}
static void evict_one(s3_t *c) {
  uint64_t small_target = (uint64_t)(c->s * c->cap);
  if (small_target < 1) small_target = 1;
  if (c->Q[0].len > 0 && ((uint64_t)c->Q[0].len > small_target || c->Q[1].len == 0)) {
    int32_t i = c->Q[0].tail; q_unlink(c, i);
    if (c->nd[i].freq >= c->t) { c->nd[i].freq = 0; q_push(c, 1, i); return; }  // promote, then evict again
    ghost_add(c, c->nd[i].id);
    map_put(&c->idx, c->nd[i].id, -1);
    c->nd[i].next = c->free_head; c->free_head = i;
    return;
  }
  for (;;) {  // main: reinsert while the frequency is positive
    int32_t i = c->Q[1].tail; q_unlink(c, i);
    if (c->nd[i].freq > 0) { c->nd[i].freq--; q_push(c, 1, i); continue; }
    map_put(&c->idx, c->nd[i].id, -1);
    c->nd[i].next = c->free_head; c->free_head = i;
    return;
  }
}
static int s3_get(s3_t *c, uint64_t id) {
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) { if (c->nd[i].freq < 3) c->nd[i].freq++; return 1; }
  while ((uint64_t)(c->Q[0].len + c->Q[1].len) >= c->cap) evict_one(c);
  i = c->free_head; c->free_head = c->nd[i].next;
  c->nd[i].id = id; c->nd[i].freq = 0;
  int32_t g = map_get(&c->gidx, id);
  if (g >= 0) { map_put(&c->gidx, id, -1); q_push(c, 1, i); } else q_push(c, 0, i);
  map_put(&c->idx, id, i);
  return 0;
}

#define NS 8
static const double SS[NS] = {0.02, 0.02, 0.1, 0.1, 0.25, 0.25, 0.5, 0.5};
static const int TT[NS] = {1, 2, 1, 2, 1, 2, 1, 2};
static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

int main(int argc, char **argv) {
  const char *trace = NULL;
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double rate = 0.05, alpha = 0.3, margin = 0.0, s0 = 0.1;
  int t0 = 2, stat = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { stat = 1; s0 = atof(argv[++i]); t0 = atoi(argv[++i]); }
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N [--static s t]\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true;
  rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = window * nwin, got = 0;
  uint64_t *ids = malloc(8 * n);
  request_t *req = new_request();
  while (got < n && read_one_req(rd, req) == 0) ids[got++] = req->obj_id;
  close_trace(rd);
  n = got; nwin = n / window;

  s3_t live; s3_init(&live, cap, s0, t0);
  int cur = 3;  // index of (0.1, 2)
  double eff = rate < 50.0 / cap ? 50.0 / cap : rate;
  uint64_t mcap = (uint64_t)(cap * eff + 0.5); if (mcap < 50) mcap = 50;
  s3_t sh[NS];
  if (!stat) for (int k = 0; k < NS; k++) s3_init(&sh[k], mcap, SS[k], TT[k]);
  double sm[NS] = {0};
  int *plan = calloc(nwin, sizeof(int));
  double *hr = calloc(nwin, sizeof(double));
  struct timespec a0, a1;
  clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, sh_h[NS] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += s3_get(&live, ids[i]);
      if (!stat && sampled(ids[i], eff)) {
        ns++;
        for (int k = 0; k < NS; k++) sh_h[k] += s3_get(&sh[k], ids[i]);
      }
    }
    hr[w] = (double)h / window;
    if (!stat && ns) {
      int best = cur;
      for (int k = 0; k < NS; k++) {
        double r = (double)sh_h[k] / ns;
        sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k];
      }
      for (int k = 0; k < NS; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = SS[cur]; live.t = TT[cur]; }  // in place
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%g,%d", w ? '>' : ' ', stat ? s0 : SS[plan[w]], stat ? t0 : TT[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\ntime_s %.4f\nreq %ld\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
