// A block cache with real data in front of a real file, to measure in-place S3-FIFO tuning on a live data path.
//
// The cache holds 4 KB blocks in memory (one buffer per slot). Every request reads one block: a hit copies it out of
// the cache, a miss reads it from the backing file with O_DIRECT (no page cache) into a free slot and copies it out.
// Eviction is S3-FIFO with libCacheSim's behaviour (as adaptive_s3fifo --compat 7). With --tune the cache is re-tuned
// in place at the end of every window from 15 miniature shadows on a 5% hash sample (the 15-setting grid, EWMA 0.3,
// margin 0), exactly as in the simulator; shadows hold IDs only.
// Trace block IDs are mapped onto the backing file by hash (the file is smaller than the traced volumes); requests are
// treated as reads. Output: hit ratio, wall time, requests per second, disk reads, latency percentiles, time spent in
// the shadows and decisions, and the plan.
//   blockcache --trace F --cap BLOCKS --backing FILE [--nreq N] [--tune] [--window W]
#define _GNU_SOURCE
#include <fcntl.h>
#include <libCacheSim.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define BS 4096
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

typedef struct { uint64_t id; int32_t prev, next; uint8_t freq, q, loading; } node_t;
typedef struct { int32_t head, tail; int64_t len; } queue_t;
typedef struct {
  uint64_t cap; double s; int t; int has_evicted;
  node_t *nd; int32_t free_head; queue_t Q[2]; map_t idx;
  uint64_t *ghost; uint64_t gcap, ghead, gn; map_t gidx;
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
static void s3_init(s3_t *c, uint64_t cap, double s, int t) {
  memset(c, 0, sizeof *c);
  c->cap = cap; c->s = s; c->t = t;
  c->nd = calloc(cap + 2, sizeof(node_t));
  for (uint64_t i = 0; i < cap + 2; i++) c->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  c->Q[0] = c->Q[1] = (queue_t){-1, -1, 0};
  map_init(&c->idx, cap);
  c->gcap = (uint64_t)(cap * 0.9); if (c->gcap < 1) c->gcap = 1;
  c->ghost = calloc(c->gcap, 8);
  map_init(&c->gidx, c->gcap);
}
static void ghost_add(s3_t *c, uint64_t id) {
  if (map_get(&c->gidx, id) >= 0) return;
  if (c->gn == c->gcap) {
    uint64_t slot = (c->ghead + c->gcap - c->gn) % c->gcap, old = c->ghost[slot];
    if (map_get(&c->gidx, old) == (int32_t)slot) map_put(&c->gidx, old, -1);
    c->gn--;
  }
  c->ghost[c->ghead] = id; map_put(&c->gidx, id, (int32_t)c->ghead);
  c->ghead = (c->ghead + 1) % c->gcap; c->gn++;
}
static void evict_one(s3_t *c) {  // the freed node index is the freed buffer slot; blocks still being read are skipped
  c->has_evicted = 1;
  uint64_t small_cap = (uint64_t)(c->s * c->cap);
  if ((uint64_t)c->Q[1].len > c->cap - small_cap || c->Q[0].len == 0) {
    for (;;) {
      int32_t i = c->Q[1].tail; q_unlink(c, i);
      if (c->nd[i].loading) { q_push(c, 1, i); continue; }
      if (c->nd[i].freq > 0) { c->nd[i].freq--; q_push(c, 1, i); continue; }
      map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; return;
    }
  }
  while (c->Q[0].len > 0) {
    int32_t i = c->Q[0].tail; q_unlink(c, i);
    if (c->nd[i].loading) { q_push(c, 0, i); continue; }
    if (c->nd[i].freq >= c->t) { c->nd[i].freq = 0; q_push(c, 1, i); continue; }
    ghost_add(c, c->nd[i].id);
    map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; return;
  }
}
// returns the slot holding id; *hit says whether it was already there (if not, the caller fills the slot)
static int32_t s3_access(s3_t *c, uint64_t id, int *hit) {
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) { if (c->nd[i].freq < 3) c->nd[i].freq++; *hit = 1; return i; }
  *hit = 0;
  while ((uint64_t)(c->Q[0].len + c->Q[1].len) >= c->cap) evict_one(c);
  i = c->free_head; c->free_head = c->nd[i].next;
  c->nd[i].id = id; c->nd[i].freq = 0; c->nd[i].loading = 0;
  int32_t g = map_get(&c->gidx, id);
  if (g >= 0) { map_put(&c->gidx, id, -1); q_push(c, 1, i); }
  else if (!c->has_evicted && (uint64_t)c->Q[0].len >= (uint64_t)(c->s * c->cap)) q_push(c, 1, i);
  else q_push(c, 0, i);
  map_put(&c->idx, id, i);
  return i;
}
static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}
static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

#define NB 64  // latency histogram: bucket k holds [2^(k/2), 2^((k+1)/2)) ns
static int bucket(double ns) { int k = 0; double b = 1; while (k < NB - 1 && ns >= b * 1.41421356) { b *= 1.41421356; k++; } return k; }
static double pct(uint64_t *h, uint64_t n, double p) {
  uint64_t c = 0, want = (uint64_t)(p * n);
  for (int k = 0; k < NB; k++) { c += h[k]; if (c > want) return pow(1.41421356, k + 1); }
  return pow(1.41421356, NB);
}

#ifndef BLOCKCACHE_MT
int main(int argc, char **argv) {
  const char *trace = NULL, *backing = NULL;
  uint64_t cap = 0;
  int64_t nreq = 3000000, window = 500000;
  int tune = 0;
  double rate = 0.05, alpha = 0.3, margin = 0.0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--backing")) backing = argv[++i];
    else if (!strcmp(argv[i], "--nreq")) nreq = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--tune")) tune = 1;
  }
  if (!trace || !cap || !backing) { fprintf(stderr, "usage: --trace F --cap BLOCKS --backing FILE [--tune]\n"); return 1; }
  int fd = open(backing, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open backing"); return 1; }
  struct stat st; fstat(fd, &st);
  uint64_t nblk = st.st_size / BS;
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = nreq;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  uint64_t *ids = malloc(8 * nreq); int64_t n = 0;
  request_t *req = new_request();
  while (n < nreq && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);

  uint8_t *pool; if (posix_memalign((void **)&pool, BS, (cap + 2) * BS)) return 1;
  memset(pool, 0, (cap + 2) * BS);  // touch the memory up front
  uint8_t *out; if (posix_memalign((void **)&out, BS, BS)) return 1;
  enum { NSET = 15 };
  double SS[NSET]; int TT[NSET];
  const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
  for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) { SS[a * 3 + b - 1] = sv[a]; TT[a * 3 + b - 1] = b; }
  int cur = 7;
  s3_t live; s3_init(&live, cap, 0.1, 2);
  s3_t sh[NSET];
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  if (tune) for (int k = 0; k < NSET; k++) s3_init(&sh[k], mcap, SS[k], TT[k]);
  double sm[NSET] = {0};
  uint64_t hist[NB] = {0}, hits = 0, reads = 0, chk = 0;
  double t_shadow = 0, T0 = now();
  int64_t nw = n / window;
  int *plan = calloc(nw + 1, sizeof(int));
  for (int64_t w = 0; w < nw; w++) {
    plan[w] = cur;
    int64_t sh_h[NSET] = {0}, ns = 0;
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      double a = now();
      int hit;
      int32_t slot = s3_access(&live, ids[i], &hit);
      uint8_t *buf = pool + (uint64_t)slot * BS;
      if (!hit) {
        off_t off = (off_t)(hh(ids[i]) % nblk) * BS;
        if (pread(fd, buf, BS, off) != BS) { perror("pread"); return 1; }
        reads++;
      } else hits++;
      memcpy(out, buf, BS);
      chk += out[ids[i] & (BS - 1)];
      double b = now();
      hist[bucket((b - a) * 1e9)]++;
      if (tune && sampled(ids[i], rate)) {
        ns++;
        for (int k = 0; k < NSET; k++) { int hk; s3_access(&sh[k], ids[i], &hk); sh_h[k] += hk; }
        t_shadow += now() - b;
      }
    }
    if (tune && ns) {
      double c0 = now();
      int best = cur;
      for (int k = 0; k < NSET; k++) { double r = (double)sh_h[k] / ns; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
      for (int k = 0; k < NSET; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = SS[cur]; live.t = TT[cur]; }
      t_shadow += now() - c0;
    }
  }
  double T = now() - T0;
  int64_t done = nw * window;
  printf("plan");
  for (int64_t w = 0; w < nw; w++) printf("%c%g,%d", w ? '>' : ' ', SS[plan[w]], TT[plan[w]]);
  printf("\nreq %ld\nhit_ratio %.6f\ndisk_reads %lu\nwall_s %.3f\nreq_per_s %.0f\n", (long)done, (double)hits / done,
         (unsigned long)reads, T, done / T);
  printf("lat_p50_us %.2f\nlat_p90_us %.2f\nlat_p99_us %.2f\n", pct(hist, done, 0.5) / 1e3, pct(hist, done, 0.9) / 1e3,
         pct(hist, done, 0.99) / 1e3);
  printf("shadow_s %.3f\nshadow_ns_per_req %.1f\nchecksum %lu\n", t_shadow, t_shadow / done * 1e9, (unsigned long)chk);
  return 0;
}
#endif
