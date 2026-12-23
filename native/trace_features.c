// Cheap workload features of the first K windows of a trace, one pass, for predicting whether whole-policy switching
// will pay later in the trace. Per window: unique ratio, share of blocks seen once in the window, share of requests to the
// top 1% and 10% of blocks, sequential share (id = previous id + 1), first-access share, reuse-gap histogram (log2
// buckets of the distance in requests to the previous access), and the share of this window's blocks that were also
// in the previous window. Prints the mean over the K windows of each feature, and the standard deviation across windows
// of the unique ratio, first-access share and overlap (how much the workload moves between windows).
//   trace_features --trace F [--window W --k K]
#include <libCacheSim.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t *key; int64_t *val; uint8_t *used; uint64_t mask, n; } map_t;
static inline uint64_t hh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
static void map_init(map_t *m, uint64_t cap) {
  uint64_t c = 64;
  while (c < cap * 2) c <<= 1;
  m->key = calloc(c, 8); m->val = calloc(c, 8); m->used = calloc(c, 1); m->mask = c - 1; m->n = 0;
}
static void map_clear(map_t *m) { memset(m->used, 0, m->mask + 1); m->n = 0; }
static int64_t *map_slot(map_t *m, uint64_t k, int *isnew) {  // no deletions; grows at half load
  if ((m->n + 1) * 2 > m->mask + 1) {
    map_t n2; map_init(&n2, (m->mask + 1));
    for (uint64_t i = 0; i <= m->mask; i++)
      if (m->used[i]) {
        uint64_t j = hh(m->key[i]) & n2.mask;
        while (n2.used[j]) j = (j + 1) & n2.mask;
        n2.used[j] = 1; n2.key[j] = m->key[i]; n2.val[j] = m->val[i]; n2.n++;
      }
    free(m->key); free(m->val); free(m->used); *m = n2;
  }
  uint64_t i = hh(k) & m->mask;
  for (; m->used[i]; i = (i + 1) & m->mask) if (m->key[i] == k) { *isnew = 0; return &m->val[i]; }
  m->used[i] = 1; m->key[i] = k; m->n++; *isnew = 1; return &m->val[i];
}
static int map_has(map_t *m, uint64_t k) {
  for (uint64_t j = hh(k) & m->mask; m->used[j]; j = (j + 1) & m->mask) if (m->key[j] == k) return 1;
  return 0;
}
static int cmp_desc(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x < y) - (x > y); }

#define NB 18
int main(int argc, char **argv) {
  const char *trace = NULL;
  int64_t window = 500000, K = 6;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--k")) K = atoll(argv[++i]);
  }
  if (!trace) { fprintf(stderr, "usage: --trace F\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = window * K;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  request_t *req = new_request();
  map_t last, cnt, prevw;
  map_init(&last, 1 << 20); map_init(&cnt, window); map_init(&prevw, window);
  const char *names[] = {"unique_ratio", "one_hit", "top1_share", "top10_share", "seq_share", "first_access", "overlap_prev"};
  enum { NF = 7 };
  double f[64][NF + NB + 1];
  int64_t t = 0, w = 0;
  uint64_t *ids = malloc(8 * window);
  int64_t *cs = malloc(8 * window);
  while (w < K) {
    int64_t n = 0;
    while (n < window && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
    if (n < window) break;
    map_clear(&cnt);
    double hist[NB + 1] = {0}, first = 0, seq = 0;
    for (int64_t i = 0; i < n; i++) {
      int nw;
      int64_t *c = map_slot(&cnt, ids[i], &nw); if (nw) *c = 0; (*c)++;
      int64_t *l = map_slot(&last, ids[i], &nw);
      if (nw) { first++; hist[0]++; }
      else { int64_t g = t - *l; int b = 0; while (b < NB - 1 && (g >> (b + 1))) b++; hist[1 + b]++; }
      *l = t; t++;
      if (i && ids[i] == ids[i - 1] + 1) seq++;
    }
    int64_t u = 0, ones = 0, inprev = 0;
    for (uint64_t s = 0; s <= cnt.mask; s++)
      if (cnt.used[s]) {
        cs[u++] = cnt.val[s]; ones += cnt.val[s] == 1;
        if (w > 0) inprev += map_has(&prevw, cnt.key[s]);
      }
    qsort(cs, u, 8, cmp_desc);
    int64_t k1 = u / 100 > 0 ? u / 100 : 1, k10 = u / 10 > 0 ? u / 10 : 1, s1 = 0, s10 = 0;
    for (int64_t i = 0; i < k10 && i < u; i++) { s10 += cs[i]; if (i < k1) s1 += cs[i]; }
    f[w][0] = (double)u / n; f[w][1] = (double)ones / u; f[w][2] = (double)s1 / n; f[w][3] = (double)s10 / n;
    f[w][4] = seq / n; f[w][5] = first / n; f[w][6] = w > 0 ? (double)inprev / u : NAN;
    for (int b = 0; b <= NB; b++) f[w][NF + b] = hist[b] / n;
    map_clear(&prevw);
    for (uint64_t s = 0; s <= cnt.mask; s++) if (cnt.used[s]) { int nw; map_slot(&prevw, cnt.key[s], &nw); }
    w++;
  }
  printf("windows %ld\n", (long)w);
  for (int j = 0; j < NF + NB + 1; j++) {
    double m = 0; int c = 0;
    for (int64_t q = 0; q < w; q++) if (!isnan(f[q][j])) { m += f[q][j]; c++; }
    if (j < NF) printf("%s %.6f\n", names[j], c ? m / c : NAN); else printf("gap%d %.6f\n", j - NF, c ? m / c : NAN);
  }
  int sdj[3] = {0, 5, 6};
  const char *sdn[3] = {"sd_unique_ratio", "sd_first_access", "sd_overlap_prev"};
  for (int z = 0; z < 3; z++) {
    double m = 0, v = 0; int c = 0;
    for (int64_t q = 0; q < w; q++) if (!isnan(f[q][sdj[z]])) { m += f[q][sdj[z]]; c++; }
    m = c ? m / c : 0;
    for (int64_t q = 0; q < w; q++) if (!isnan(f[q][sdj[z]])) v += (f[q][sdj[z]] - m) * (f[q][sdj[z]] - m);
    printf("%s %.6f\n", sdn[z], c > 1 ? sqrt(v / (c - 1)) : NAN);
  }
  return 0;
}
