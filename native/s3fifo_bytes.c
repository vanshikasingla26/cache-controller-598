// S3-FIFO with real object sizes, re-tuned in place, window by window, from sampled shadows. The byte-size version of
// adaptive_s3fifo.c, with libCacheSim's S3-FIFO behaviour (warm-up into the main queue until the first eviction, a ghost
// FIFO of 0.9 x the cache in bytes without duplicate IDs, eviction from the main queue when it holds more than its share,
// objects not smaller than the small queue are not admitted unless they hit the ghost).
//   s3fifo_bytes --trace F --cap BYTES --static s t            fixed setting
//   s3fifo_bytes --trace F --cap BYTES [--alpha a --margin m --rate r --objective req|byte]
//                                                              in-place tuning over the 15-setting grid
// The objective picks what the shadows compare: request hit ratio (default) or byte hit ratio.
// Output: "plan ...", "hr w1 ..", "bhr w1 ..", "time_s", "req".
#include <libCacheSim.h>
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

typedef struct { uint64_t id; uint32_t size; int32_t prev, next; uint8_t q, freq; } node_t;
typedef struct { int32_t head, tail; uint64_t bytes; } queue_t;
typedef struct { uint64_t id; uint32_t size; } gent_t;
typedef struct {
  uint64_t cap; double s; int t; int has_evicted;
  node_t *nd; int32_t ncap, free_head; queue_t Q[2]; map_t idx;
  gent_t *g; uint64_t gslots, ghead, gn, gbytes, gcap; map_t gidx;  // ghost ring, bounded in bytes
} s3_t;

static void s3_init(s3_t *c, uint64_t cap, double s, int t) {
  memset(c, 0, sizeof *c);
  c->cap = cap; c->s = s; c->t = t;
  c->ncap = 1024; c->nd = malloc(sizeof(node_t) * c->ncap);
  for (int32_t i = 0; i < c->ncap; i++) c->nd[i].next = i + 1 < c->ncap ? i + 1 : -1;
  c->free_head = 0;
  c->Q[0] = c->Q[1] = (queue_t){-1, -1, 0};
  map_init(&c->idx, 1024);
  c->gcap = (uint64_t)(cap * 0.9); c->gslots = 1024; c->g = malloc(sizeof(gent_t) * c->gslots);
  map_init(&c->gidx, 1024);
}
static int32_t node_alloc(s3_t *c) {
  if (c->free_head < 0) {
    int32_t old = c->ncap; c->ncap *= 2; c->nd = realloc(c->nd, sizeof(node_t) * c->ncap);
    for (int32_t i = old; i < c->ncap; i++) c->nd[i].next = i + 1 < c->ncap ? i + 1 : -1;
    c->free_head = old;
  }
  int32_t i = c->free_head; c->free_head = c->nd[i].next; return i;
}
static void node_free(s3_t *c, int32_t i) { c->nd[i].next = c->free_head; c->free_head = i; }
static void q_push(s3_t *c, int q, int32_t i) {
  node_t *n = &c->nd[i]; n->q = q; n->prev = -1; n->next = c->Q[q].head;
  if (c->Q[q].head >= 0) c->nd[c->Q[q].head].prev = i; else c->Q[q].tail = i;
  c->Q[q].head = i; c->Q[q].bytes += n->size;
}
static void q_unlink(s3_t *c, int32_t i) {
  node_t *n = &c->nd[i]; int q = n->q;
  if (n->prev >= 0) c->nd[n->prev].next = n->next; else c->Q[q].head = n->next;
  if (n->next >= 0) c->nd[n->next].prev = n->prev; else c->Q[q].tail = n->prev;
  c->Q[q].bytes -= n->size;
}
static void ghost_pop(s3_t *c) {  // drop the oldest ghost entry
  uint64_t slot = (c->ghead + c->gslots - c->gn) % c->gslots;
  gent_t e = c->g[slot];
  if (map_get(&c->gidx, e.id) == (int32_t)slot) map_put(&c->gidx, e.id, -1);
  c->gbytes -= e.size; c->gn--;
}
static void ghost_add(s3_t *c, uint64_t id, uint32_t size) {
  if (map_get(&c->gidx, id) >= 0 || size > c->gcap) return;
  while (c->gbytes + size > c->gcap && c->gn) ghost_pop(c);
  if (c->gn == c->gslots) {  // grow the ring, keeping order oldest..newest at 0..gn-1
    gent_t *ng = malloc(sizeof(gent_t) * c->gslots * 2);
    for (uint64_t k = 0; k < c->gn; k++) ng[k] = c->g[(c->ghead + c->gslots - c->gn + k) % c->gslots];
    free(c->g); c->g = ng; c->gslots *= 2; c->ghead = c->gn;
    for (uint64_t k = 0; k < c->gn; k++) if (map_get(&c->gidx, c->g[k].id) >= 0) map_put(&c->gidx, c->g[k].id, (int32_t)k);
  }
  c->g[c->ghead] = (gent_t){id, size}; map_put(&c->gidx, id, (int32_t)c->ghead);
  c->ghead = (c->ghead + 1) % c->gslots; c->gn++; c->gbytes += size;
}
static void evict_one(s3_t *c) {
  c->has_evicted = 1;
  uint64_t small_cap = (uint64_t)(c->s * c->cap);
  if (c->Q[1].bytes > c->cap - small_cap || c->Q[0].bytes == 0) {
    while (c->Q[1].tail >= 0) {
      int32_t i = c->Q[1].tail; q_unlink(c, i);
      if (c->nd[i].freq > 0) { c->nd[i].freq--; q_push(c, 1, i); continue; }
      map_put(&c->idx, c->nd[i].id, -1); node_free(c, i); return;
    }
    return;
  }
  while (c->Q[0].tail >= 0) {
    int32_t i = c->Q[0].tail; q_unlink(c, i);
    if (c->nd[i].freq >= c->t) { c->nd[i].freq = 0; q_push(c, 1, i); continue; }
    ghost_add(c, c->nd[i].id, c->nd[i].size);
    map_put(&c->idx, c->nd[i].id, -1); node_free(c, i); return;
  }
}
static int s3_get(s3_t *c, uint64_t id, uint32_t size) {
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) { if (c->nd[i].freq < 3) c->nd[i].freq++; return 1; }
  if (size > c->cap) return 0;
  int32_t gs = map_get(&c->gidx, id);
  int in_ghost = gs >= 0;
  if (in_ghost) {  // remove from the ghost: free its bytes now; the ring slot stays, empty, until popped
    map_put(&c->gidx, id, -1); c->gbytes -= c->g[gs].size; c->g[gs].size = 0;
  }
  uint64_t small_cap = (uint64_t)(c->s * c->cap);
  if (!in_ghost && size >= small_cap) return 0;  // libCacheSim: too large for the small queue, not admitted
  while (c->Q[0].bytes + c->Q[1].bytes + size > c->cap && (c->Q[0].tail >= 0 || c->Q[1].tail >= 0)) evict_one(c);
  i = node_alloc(c);
  c->nd[i].id = id; c->nd[i].size = size; c->nd[i].freq = 0;
  if (in_ghost) q_push(c, 1, i);
  else if (!c->has_evicted && c->Q[0].bytes >= small_cap) q_push(c, 1, i);
  else q_push(c, 0, i);
  map_put(&c->idx, id, i);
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
  double rate = 0.05, alpha = 0.3, margin = 0.0, s0 = 0.1;
  int stat = 0, t0 = 2, byte_obj = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { stat = 1; s0 = atof(argv[++i]); t0 = atoi(argv[++i]); }
    else if (!strcmp(argv[i], "--objective")) byte_obj = !strcmp(argv[++i], "byte");
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap BYTES [--static s t]\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = false;
  rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = window * nwin, got = 0;
  uint64_t *ids = malloc(8 * n); uint32_t *sz = malloc(4 * n);
  request_t *req = new_request();
  while (got < n && read_one_req(rd, req) == 0) {
    ids[got] = req->obj_id; sz[got] = req->obj_size > 0xffffffffULL ? 0xffffffffU : (uint32_t)req->obj_size; got++;
  }
  close_trace(rd);
  n = got; nwin = n / window;

  enum { NSET = 15 };
  double SS[NSET]; int TT[NSET];
  const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
  for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) { SS[a * 3 + b - 1] = sv[a]; TT[a * 3 + b - 1] = b; }
  int cur = 7;  // (0.1, 2)
  s3_t live; s3_init(&live, cap, stat ? s0 : 0.1, stat ? t0 : 2);
  s3_t *sh = malloc(sizeof(s3_t) * NSET);
  uint64_t mcap = (uint64_t)(cap * rate);
  if (!stat) for (int k = 0; k < NSET; k++) s3_init(&sh[k], mcap, SS[k], TT[k]);
  double sm[NSET] = {0}, *hr = calloc(nwin, sizeof(double)), *bhr = calloc(nwin, sizeof(double));
  int *plan = calloc(nwin, sizeof(int));
  struct timespec a0, a1;
  clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0; uint64_t hb = 0, tb = 0;
    double shv[NSET] = {0}, shtot = 0;
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      int hit = s3_get(&live, ids[i], sz[i]);
      h += hit; hb += hit ? sz[i] : 0; tb += sz[i];
      if (!stat && sampled(ids[i], rate)) {
        shtot += byte_obj ? sz[i] : 1;
        for (int k = 0; k < NSET; k++) if (s3_get(&sh[k], ids[i], sz[i])) shv[k] += byte_obj ? sz[i] : 1;
      }
    }
    hr[w] = (double)h / window; bhr[w] = tb ? (double)hb / tb : 0;
    if (!stat && shtot > 0) {
      int best = cur;
      for (int k = 0; k < NSET; k++) { double r = shv[k] / shtot; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
      for (int k = 0; k < NSET; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = SS[cur]; live.t = TT[cur]; }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%g,%d", w ? '>' : ' ', stat ? s0 : SS[plan[w]], stat ? t0 : TT[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\nbhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", bhr[w]);
  printf("\ntime_s %.4f\nreq %ld\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
