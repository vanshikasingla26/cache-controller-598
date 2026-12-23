// Reference runner with real object sizes, on libCacheSim (fixed library). Used to check native/s3fifo_bytes.c and
// to give byte-mode baselines.
//   lcs_bytes --trace F --unique [--nreq N]                  -> unique_objects U, unique_bytes B over the first N requests
//   lcs_bytes --trace F --cap BYTES --policy NAME [--window W --nwin K]
//       NAME: S3FIFO (s=0.1, t=2), LRU, ARC, Sieve, WTinyLFU, TwoQ
//       prints "hr w1 .. wK" (request hit ratio per window) and "bhr w1 .. wK" (byte hit ratio per window)
#include <libCacheSim.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static cache_t *make(const char *name, uint64_t cap) {
  common_cache_params_t p = {.cache_size = cap, .default_ttl = 86400 * 300, .hashpower = 24,
                             .consider_obj_metadata = false, .n_total_req = 0};
  if (!strcmp(name, "S3FIFO")) return S3FIFO_init(p, "small-size-ratio=0.1,ghost-size-ratio=0.9,move-to-main-threshold=2");
  if (!strcmp(name, "LRU")) return LRU_init(p, NULL);
  if (!strcmp(name, "ARC")) return ARC_init(p, NULL);
  if (!strcmp(name, "Sieve")) return Sieve_init(p, NULL);
  if (!strcmp(name, "WTinyLFU")) return WTinyLFU_init(p, "main-cache=SLRU, window-size=0.01");
  if (!strcmp(name, "TwoQ")) return TwoQ_init(p, NULL);
  fprintf(stderr, "unknown policy %s\n", name);
  exit(1);
}

int main(int argc, char **argv) {
  const char *trace = NULL, *policy = NULL;
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  int unique = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--policy")) policy = argv[++i];
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nreq")) { int64_t n = atoll(argv[++i]); nwin = n / window; }
    else if (!strcmp(argv[i], "--unique")) unique = 1;
  }
  if (!trace || (!unique && (!cap || !policy))) {
    fprintf(stderr, "usage: --trace F (--unique | --cap BYTES --policy NAME)\n");
    return 1;
  }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = false;
  rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  request_t *req = new_request();
  if (unique) {
    GHashTable *seen = g_hash_table_new(g_int64_hash, g_int64_equal);
    uint64_t ub = 0, n = 0;
    int64_t *keys = malloc(sizeof(int64_t) * window * nwin);
    while (n < (uint64_t)(window * nwin) && read_one_req(rd, req) == 0) {
      keys[n] = (int64_t)req->obj_id;
      if (!g_hash_table_contains(seen, &keys[n])) { g_hash_table_add(seen, &keys[n]); ub += req->obj_size; }
      n++;
    }
    printf("req %lu\nunique_objects %u\nunique_bytes %lu\n", (unsigned long)n, g_hash_table_size(seen), (unsigned long)ub);
    return 0;
  }
  cache_t *c = make(policy, cap);
  double *hr = calloc(nwin, sizeof(double)), *bhr = calloc(nwin, sizeof(double));
  int64_t w = 0, i = 0, h = 0, n_in = 0;
  uint64_t hb = 0, tb = 0;
  while (w < nwin && read_one_req(rd, req) == 0) {
    if (c->get(c, req)) { h++; hb += req->obj_size; }
    tb += req->obj_size;
    if (++i == window) {
      hr[w] = (double)h / window; bhr[w] = tb ? (double)hb / tb : 0;
      w++; i = 0; h = 0; hb = 0; tb = 0;
    }
    n_in++;
  }
  printf("hr");
  for (int64_t k = 0; k < w; k++) printf(" %.10f", hr[k]);
  printf("\nbhr");
  for (int64_t k = 0; k < w; k++) printf(" %.10f", bhr[k]);
  printf("\nreq %ld\n", (long)n_in);
  return 0;
}
