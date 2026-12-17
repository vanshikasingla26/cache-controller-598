// Native shift-aware cache controller on top of libCacheSim (C).
//
// One pass over a trace, request by request:
//   - the live cache serves every request;
//   - a request whose block ID falls in the hash sample (same hash as scripts/hybrid_selector.py) also goes to one
//     miniature shadow cache per candidate policy (17 candidates, capacity scaled by the sampling rate, floor 50);
//   - at the end of each window the controller reads the shadows' hit rates for that window and decides with the
//     margin rule, the history rule (EWMA / mean of the last h windows), the persistence-weighted history rule, or
//     the break-even rule (--rule model: switch when smoothed lead > cost * (1 - rho) / rho, no tuned margin);
//   - on a switch it builds the new policy and carries the resident blocks over, oldest first, giving one extra
//     access to blocks seen at least twice in the window just finished (as run_plan in scripts/s3fifo_tuning.py).
// With --plain it runs only the live default cache, for the time baseline; --fixed NAME runs one policy alone.
//
// Output (stdout, one line each): "plan a>b>...", "hr w1 w2 ...", "time_s X", "req N", "shadow_entries N",
// "maxrss_kb N" (peak resident memory of the process).
//
// Build: see native/build.sh
#include <glib.h>
#include <libCacheSim.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define NC 17
static const char *CNAME[NC] = {
    "S3FIFO(s=0.02,t=1)", "S3FIFO(s=0.02,t=2)", "S3FIFO(s=0.1,t=1)", "S3FIFO(s=0.1,t=2)",
    "S3FIFO(s=0.25,t=1)", "S3FIFO(s=0.25,t=2)", "S3FIFO(s=0.5,t=1)", "S3FIFO(s=0.5,t=2)",
    "LRU", "LFU", "ARC", "LeCaR", "Cacheus", "S3FIFO", "Sieve", "WTinyLFU", "LHD"};
static const int DEFAULT = 3;  // S3FIFO(s=0.1,t=2)
static const double S_RATIO[8] = {0.02, 0.02, 0.1, 0.1, 0.25, 0.25, 0.5, 0.5};
static const int T_THR[8] = {1, 2, 1, 2, 1, 2, 1, 2};
static int HASHPOWER = 24;
static int USE[NC] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};  // candidates the controller considers

static cache_t *make(int c, uint64_t cap) {
  common_cache_params_t p = {.cache_size = cap, .default_ttl = 86400 * 300, .hashpower = HASHPOWER,
                             .consider_obj_metadata = false
#ifdef LCS_MASTER
                             , .n_total_req = 0
#endif
  };
  char buf[160];
  if (c < 8 || c == 13) {
    double s = c < 8 ? S_RATIO[c] : 0.1;
    int t = c < 8 ? T_THR[c] : 2;
    snprintf(buf, sizeof buf, "small-size-ratio=%g, ghost-size-ratio=0.9, move-to-main-threshold=%d", s, t);
    return S3FIFO_init(p, buf);
  }
  switch (c) {
    case 8: return LRU_init(p, NULL);
    case 9: return LFU_init(p, NULL);
    case 10: return ARC_init(p, NULL);
    case 11: return LeCaR_init(p, NULL);
    case 12: return Cacheus_init(p, NULL);
    case 14: return Sieve_init(p, NULL);
    case 15: return WTinyLFU_init(p, "main-cache=SLRU, window-size=0.01");
    case 16: return LHD_init(p, NULL);
  }
  return NULL;
}

// baselines from the literature, run alone with --baseline NAME (fixed library build only)
#ifdef LCS_MASTER
#ifdef LCS_ML
#define NB 12
#else
#define NB 9
#endif
static const char *BNAME[] = {"LIRS", "TwoQ", "ClockPro", "Hyperbolic", "CAR", "SLRU", "QDLP", "S3LRU", "Belady",
                              "GLCache", "LRB", "ThreeLCache"};
static cache_t *make_baseline(int b, uint64_t cap) {
  common_cache_params_t p = {.cache_size = cap, .default_ttl = 86400 * 300, .hashpower = HASHPOWER,
                             .consider_obj_metadata = false, .n_total_req = 0};
  switch (b) {
    case 0: return LIRS_init(p, NULL);
    case 1: return TwoQ_init(p, NULL);
    case 2: return ClockPro_init(p, NULL);
    case 3: return Hyperbolic_init(p, NULL);
    case 4: return CAR_init(p, NULL);
    case 5: return SLRU_init(p, NULL);
    case 6: return QDLP_init(p, NULL);
    case 7: return S3LRU_init(p, NULL);
    case 8: return Belady_init(p, NULL);
#ifdef LCS_ML
    case 9: return GLCache_init(p, NULL);
    case 10: return LRB_init(p, NULL);
    case 11: return ThreeLCache_init(p, NULL);
#endif
  }
  return NULL;
}
#endif

static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

// per-block bookkeeping for carry: open-addressing hash table keyed by block ID (linear probing, grows at 50%)
typedef struct { uint64_t id; int64_t last; int32_t cnt_prev, cnt_cur; } meta_t;
typedef struct { meta_t *slot; uint8_t *used; uint64_t mask, n; } mtab_t;
static void mt_init(mtab_t *t, uint64_t cap) {
  uint64_t c = 1024;
  while (c < cap * 2) c <<= 1;
  t->slot = calloc(c, sizeof(meta_t)); t->used = calloc(c, 1); t->mask = c - 1; t->n = 0;
}
static inline uint64_t mt_hash(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
static meta_t *mt_get(mtab_t *t, uint64_t id);
static void mt_grow(mtab_t *t) {
  mtab_t n2; uint64_t c = (t->mask + 1) * 2;
  n2.slot = calloc(c, sizeof(meta_t)); n2.used = calloc(c, 1); n2.mask = c - 1; n2.n = 0;
  for (uint64_t i = 0; i <= t->mask; i++)
    if (t->used[i]) { meta_t *m = mt_get(&n2, t->slot[i].id); *m = t->slot[i]; }
  free(t->slot); free(t->used); *t = n2;
}
static meta_t *mt_get(mtab_t *t, uint64_t id) {  // find or insert
  uint64_t i = mt_hash(id) & t->mask;
  while (t->used[i]) {
    if (t->slot[i].id == id) return &t->slot[i];
    i = (i + 1) & t->mask;
  }
  if ((t->n + 1) * 2 > t->mask + 1) { mt_grow(t); return mt_get(t, id); }
  t->used[i] = 1; t->n++;
  t->slot[i] = (meta_t){.id = id};
  return &t->slot[i];
}
typedef struct { uint64_t id; int64_t last; } res_t;
static int by_last(const void *a, const void *b) {
  int64_t x = ((const res_t *)a)->last, y = ((const res_t *)b)->last;
  return (x > y) - (x < y);
}

static double rho_est(double rates[][NC], int upto) {  // persistence slope, as scripts/persistence_rule.py
  if (upto < 3) return 1.0;
  double sxy = 0, sxx = 0;
  for (int c = 0; c < NC; c++) {
    if (c == DEFAULT || !USE[c]) continue;
    for (int w = 0; w + 1 < upto; w++) {
      double x = rates[w][c] - rates[w][DEFAULT], y = rates[w + 1][c] - rates[w + 1][DEFAULT];
      sxy += x * y; sxx += x * x;
    }
  }
  if (sxx <= 0) return 1.0;
  double r = sxy / sxx;
  return r < 0 ? 0 : (r > 1 ? 1 : r);
}

static double smooth(double rates[][NC], int c, int upto, int ewma, double p) {
  if (!ewma) {
    int h = (int)p, from = upto - h < 0 ? 0 : upto - h;
    double s = 0;
    for (int w = from; w < upto; w++) s += rates[w][c];
    return s / (upto - from);
  }
  double s = rates[0][c];
  for (int w = 1; w < upto; w++) s = p * rates[w][c] + (1 - p) * s;
  return s;
}

int main(int argc, char **argv) {
  const char *trace = NULL, *rule = "persist", *smoother = "ewma";
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double margin = 0.5, sparam = 0.3, rate = 0.05, cost = 0.6;
  int plain = 0, all_fixed = 0, fixed = -1, baseline = -1, prof_meta_only = 0, prof_shadow_only = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rule")) rule = argv[++i];
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--cost")) cost = atof(argv[++i]);  // switching cost in hit-rate points (rule model)
    else if (!strcmp(argv[i], "--smoother")) smoother = argv[++i];
    else if (!strcmp(argv[i], "--param")) sparam = atof(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--hashpower")) HASHPOWER = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--plain")) plain = 1;
    else if (!strcmp(argv[i], "--all-fixed")) all_fixed = 1;
    else if (!strcmp(argv[i], "--cands")) {  // comma-separated subset of candidates; the default is always kept
      char *list = strdup(argv[++i]);
      for (int c = 0; c < NC; c++) USE[c] = (c == DEFAULT);
      for (char *tok = strtok(list, ","); tok; tok = strtok(NULL, ","))
        for (int c = 0; c < NC; c++) if (!strcmp(tok, CNAME[c])) USE[c] = 1;
    }  // every candidate alone, one after another
    else if (!strcmp(argv[i], "--profile-meta-only")) prof_meta_only = 1;     // cost breakdown: bookkeeping only
    else if (!strcmp(argv[i], "--profile-shadows-only")) prof_shadow_only = 1; // cost breakdown: shadows only
#ifdef LCS_MASTER
    else if (!strcmp(argv[i], "--baseline")) {  // a policy from the literature alone (or Belady, the offline optimum)
      const char *nm = argv[++i];
      for (int b = 0; b < NB; b++) if (!strcmp(nm, BNAME[b])) baseline = b;
      if (baseline < 0) { fprintf(stderr, "unknown baseline %s\n", nm); return 1; }
    }
#endif
    else if (!strcmp(argv[i], "--fixed")) {  // run one policy alone, no controller
      const char *nm = argv[++i];
      for (int c = 0; c < NC; c++) if (!strcmp(nm, CNAME[c])) fixed = c;
      if (fixed < 0) { fprintf(stderr, "unknown policy %s\n", nm); return 1; }
      plain = 1;
    }
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N [...]\n"); return 1; }
  int ewma = !strcmp(smoother, "ewma");
  int persist = !strcmp(rule, "persist"), model = !strcmp(rule, "model"), use_hist = strcmp(rule, "margin") != 0;

  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true;
  rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  // read the requests into memory first, so that timing covers the caches and the controller only
  int64_t n = window * nwin;
  uint64_t *ids = malloc(sizeof(uint64_t) * n);
  int64_t *nexts = malloc(sizeof(int64_t) * n);  // next access time from the oracle trace (Belady only)
  int64_t *clocks = malloc(sizeof(int64_t) * n); // wall-clock time of each request (learned baselines only)
  request_t *req = new_request();
  int64_t got = 0;
  while (got < n && read_one_req(rd, req) == 0) {
    nexts[got] = req->next_access_vtime; clocks[got] = req->clock_time; ids[got++] = req->obj_id;
  }
  close_trace(rd);
  n = got;
  nwin = n / window;

#ifdef LCS_MASTER
  if (baseline >= 0) {
    // the learned policies work in bytes and train on wall-clock intervals: give every block 4 KB (the same as unit
    // sizes for every other policy) and pass the trace's timestamps
    int bytes = baseline >= 9;
    req->obj_size = bytes ? 4096 : 1;
    cache_t *cc = make_baseline(baseline, bytes ? cap * 4096 : cap);
    printf("hr");
    for (int64_t w = 0; w < nwin; w++) {
      int64_t h = 0;
      for (int64_t i = w * window; i < (w + 1) * window; i++) {
        req->obj_id = ids[i];
        req->next_access_vtime = nexts[i] < 0 ? INT64_MAX : nexts[i];
        req->clock_time = clocks[i];
        h += cc->get(cc, req);
      }
      printf(" %.10f", (double)h / window);
    }
    printf("\nreq %ld\n", (long)n);
    return 0;
  }
#endif
  if (all_fixed) {  // per-window hit rates of each candidate running alone (the "continuous" rates)
    req->obj_size = 1;
    for (int c = 0; c < NC; c++) {
      cache_t *cc = make(c, cap);
      printf("fixed %s", CNAME[c]);
      for (int64_t w = 0; w < nwin; w++) {
        int64_t h = 0;
        for (int64_t i = w * window; i < (w + 1) * window; i++) { req->obj_id = ids[i]; h += cc->get(cc, req); }
        printf(" %.10f", (double)h / window);
      }
      printf("\n");
      cc->cache_free(cc);
    }
    printf("req %ld\n", (long)n);
    return 0;
  }
  double eff = rate < 50.0 / cap ? 50.0 / cap : rate;
  uint64_t mcap = (uint64_t)llround(cap * eff);
  if (mcap < 50) mcap = 50;
  int cur = fixed >= 0 ? fixed : DEFAULT;
  cache_t *live = make(cur, cap);
  cache_t *sh[NC];
  if (!plain)
    for (int c = 0; c < NC; c++) sh[c] = USE[c] ? make(c, mcap) : NULL;
  double (*rates)[NC] = calloc(nwin, sizeof(double[NC]));
  double *hr = calloc(nwin, sizeof(double));
  int *plan = calloc(nwin, sizeof(int));
  mtab_t meta;
  if (!plain) mt_init(&meta, 1 << 20);
  req->obj_size = 1;

  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  for (int64_t w = 0; w < nwin; w++) {
    if (w > 0 && !plain) {
      int best = 0;
      while (!USE[best]) best++;
      double sm[NC];
      for (int c = 0; c < NC; c++) sm[c] = !USE[c] ? -1 : use_hist ? smooth(rates, c, w, ewma, sparam) : rates[w - 1][c];
      for (int c = 1; c < NC; c++) if (USE[c] && sm[c] > sm[best]) best = c;
      double lead = (sm[best] - sm[cur]) * 100;
      if (persist) lead *= rho_est(rates, w);
      if (model) {  // break-even rule: leads that decay geometrically with ratio rho are worth lead*rho/(1-rho);
                    // switch when that exceeds the cost. Before 3 windows rho is taken as 0.5. No tuned margin.
        double rho = w < 3 ? 0.5 : rho_est(rates, w);
        margin = rho >= 0.999 ? 0 : (rho <= 0.001 ? 1e9 : cost * (1 - rho) / rho);
      }
      if (lead > margin && best != cur) {
        cache_t *nw = make(best, cap);
        res_t *res = malloc(sizeof(res_t) * (size_t)meta.n);
        int64_t nr = 0;
        for (uint64_t j = 0; j <= meta.mask; j++) {
          if (!meta.used[j]) continue;
          req->obj_id = meta.slot[j].id;
          if (live->find(live, req, false) != NULL) res[nr++] = (res_t){meta.slot[j].id, meta.slot[j].last};
        }
        qsort(res, nr, sizeof(res_t), by_last);
        for (int64_t i = 0; i < nr; i++) {
          req->obj_id = res[i].id;
          nw->insert(nw, req);
          meta_t *m = mt_get(&meta, res[i].id);
          if (m->cnt_prev >= 2) nw->get(nw, req);
        }
        free(res);
        live->cache_free(live);
        live = nw;
        cur = best;
      }
    }
    plan[w] = cur;
    int64_t hits = 0, ns = 0, shits[NC] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      req->obj_id = ids[i];
      hits += live->get(live, req);
      if (plain) continue;
      if (prof_shadow_only) goto shadows;
      meta_t *m = mt_get(&meta, ids[i]);
      m->last = i;
      m->cnt_cur++;
      if (prof_meta_only) continue;
    shadows:
      if (sampled(ids[i], eff)) {
        ns++;
        for (int c = 0; c < NC; c++) if (USE[c]) shits[c] += sh[c]->get(sh[c], req);
      }
    }
    if (!plain) {  // window counts: current -> previous
      for (uint64_t j = 0; j <= meta.mask; j++)
        if (meta.used[j]) { meta.slot[j].cnt_prev = meta.slot[j].cnt_cur; meta.slot[j].cnt_cur = 0; }
      for (int c = 0; c < NC; c++) rates[w][c] = ns ? (double)shits[c] / ns : 0;
    }
    hr[w] = (double)hits / window;
  }
  clock_gettime(CLOCK_MONOTONIC, &t1);
  double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%s", w ? '>' : ' ', CNAME[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  int64_t sent = 0;
  if (!plain)
    for (int c = 0; c < NC; c++) if (USE[c]) sent += sh[c]->get_n_obj(sh[c]);
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("\ntime_s %.4f\nreq %ld\nshadow_entries %ld\nmaxrss_kb %ld\n", secs, (long)n, (long)sent, ru.ru_maxrss);
  return 0;
}
