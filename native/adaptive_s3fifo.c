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
#include <sys/resource.h>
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
#define NSMAX 32
static double SS[NSMAX] = {0.02, 0.02, 0.1, 0.1, 0.25, 0.25, 0.5, 0.5};
static int TT[NSMAX] = {1, 2, 1, 2, 1, 2, 1, 2};
static int NSET = NS;  // --wide: 15 settings, s in {0.01, 0.05, 0.1, 0.2, 0.4} x t in {1, 2, 3} (in-place mode only)
static inline int sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

// ---------------------------------------------------------------------------------------------------------------
// --hybrid: in-place S3-FIFO tuning plus switching to another policy family when its lead is persistent.
// The live cache is either this file's S3-FIFO (re-tuned in place as above) or one of 8 other policies from
// libCacheSim. Shadows: the 8 S3-FIFO settings (this implementation) and the 8 other policies, on the same sample.
// At each window end: within S3-FIFO the best smoothed setting is taken in place (EWMA weight --alpha); across
// families the persistence rule of the controller decides (EWMA --palpha on the shadow rates, lead over the current
// policy weighted by the persistence slope rho, switch if above --pmargin), and a switch carries the resident blocks
// over oldest first, with one extra access for blocks seen at least twice in the window just finished.
#define NO 8
static const char *ONAME[NO] = {"LRU", "LFU", "ARC", "LeCaR", "Cacheus", "Sieve", "WTinyLFU", "LHD"};
static int HP = 24;
static cache_t *make_other(int c, uint64_t cap) {
  common_cache_params_t p = {.cache_size = cap, .default_ttl = 86400 * 300, .hashpower = HP,
                             .consider_obj_metadata = false
#ifdef LCS_MASTER
                             , .n_total_req = 0
#endif
  };
  switch (c) {
    case 0: return LRU_init(p, NULL);
    case 1: return LFU_init(p, NULL);
    case 2: return ARC_init(p, NULL);
    case 3: return LeCaR_init(p, NULL);
    case 4: return Cacheus_init(p, NULL);
    case 5: return Sieve_init(p, NULL);
    case 6: return WTinyLFU_init(p, "main-cache=SLRU, window-size=0.01");
    case 7: return LHD_init(p, NULL);
  }
  return NULL;
}
typedef struct { int64_t last; int32_t cnt_prev, cnt_cur; } hm_t;
typedef struct { uint64_t id; int64_t last; } res_t;
static int by_last(const void *a, const void *b) {
  int64_t x = ((const res_t *)a)->last, y = ((const res_t *)b)->last;
  return (x > y) - (x < y);
}
#define NA (NS + NO)  // all shadows: 0..7 S3-FIFO settings, 8..15 other policies; default is S3-FIFO (0.1, 2) = 3
static double rho_all(double r[][NA], int upto) {
  if (upto < 3) return 1.0;
  double sxy = 0, sxx = 0;
  for (int c = 0; c < NA; c++) {
    if (c == 3) continue;
    for (int w = 0; w + 1 < upto; w++) {
      double x = r[w][c] - r[w][3], y = r[w + 1][c] - r[w + 1][3];
      sxy += x * y; sxx += x * x;
    }
  }
  if (sxx <= 0) return 1.0;
  double v = sxy / sxx;
  return v < 0 ? 0 : (v > 1 ? 1 : v);
}
static int hybrid_main(uint64_t *ids, int64_t n, int64_t window, int64_t nwin, uint64_t cap, double rate,
                       double alpha, double palpha, double pmargin) {
  request_t *req = new_request();
  req->obj_size = 1;
  double eff = rate < 50.0 / cap ? 50.0 / cap : rate;
  uint64_t mcap = (uint64_t)(cap * eff + 0.5); if (mcap < 50) mcap = 50;
  s3_t s3sh[NS]; cache_t *osh[NO];
  for (int k = 0; k < NS; k++) s3_init(&s3sh[k], mcap, SS[k], TT[k]);
  for (int k = 0; k < NO; k++) osh[k] = make_other(k, mcap);
  s3_t *s3 = malloc(sizeof(s3_t)); s3_init(s3, cap, 0.1, 2);
  cache_t *other = NULL;
  int cur = 3;  // 0..7: S3-FIFO setting (live = s3), 8..15: other policy (live = other)
  double (*rates)[NA] = calloc(nwin, sizeof(double[NA]));
  double smA[NA] = {0}, smP[NA] = {0};
  int *plan = calloc(nwin, sizeof(int));
  double *hr = calloc(nwin, sizeof(double));
  // per-block bookkeeping for carry (simple open-addressing map from this file: id -> slot in a side array)
  map_t mi; map_init(&mi, 1 << 20);
  hm_t *meta = malloc(sizeof(hm_t) * (1 << 20)); int64_t mcapn = 1 << 20, mn = 0;
  uint64_t *mid = malloc(8 * (1 << 20));
  struct timespec a0, a1;
  clock_gettime(CLOCK_MONOTONIC, &a0);
  int switches = 0;
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, sh_h[NA] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      uint64_t id = ids[i];
      if (cur < NS) h += s3_get(s3, id);
      else { req->obj_id = id; h += other->get(other, req); }
      int32_t j = map_get(&mi, id);
      if (j < 0) {
        if (mn == mcapn) { mcapn *= 2; meta = realloc(meta, sizeof(hm_t) * mcapn); mid = realloc(mid, 8 * mcapn); }
        j = (int32_t)mn++; meta[j] = (hm_t){0, 0, 0}; mid[j] = id; map_put(&mi, id, j);
      }
      meta[j].last = i; meta[j].cnt_cur++;
      if (sampled(id, eff)) {
        ns++;
        for (int k = 0; k < NS; k++) sh_h[k] += s3_get(&s3sh[k], id);
        req->obj_id = id;
        for (int k = 0; k < NO; k++) sh_h[NS + k] += osh[k]->get(osh[k], req);
      }
    }
    hr[w] = (double)h / window;
    for (int64_t j = 0; j < mn; j++) { meta[j].cnt_prev = meta[j].cnt_cur; meta[j].cnt_cur = 0; }
    if (!ns) continue;
    for (int k = 0; k < NA; k++) {
      double r = (double)sh_h[k] / ns;
      rates[w][k] = r;
      smA[k] = w == 0 ? r : alpha * r + (1 - alpha) * smA[k];
      smP[k] = w == 0 ? r : palpha * r + (1 - palpha) * smP[k];
    }
    if (w + 1 >= nwin) break;
    // the policy-level decision (persistence rule over all 16)
    int best = 0;
    for (int k = 1; k < NA; k++) if (smP[k] > smP[best]) best = k;
    double lead = (smP[best] - smP[cur]) * 100 * rho_all(rates, (int)w + 1);
    int target = cur;
    int best_fam_s3 = best < NS, cur_fam_s3 = cur < NS;
    if (lead > pmargin && best_fam_s3 != cur_fam_s3) target = best;          // change of family
    else if (!cur_fam_s3 && !best_fam_s3 && best != cur && lead > pmargin) target = best;  // other -> other
    if (cur_fam_s3 && target == cur) {  // stay in S3-FIFO: re-tune in place with the S3-FIFO smoothing
      int b = cur;
      for (int k = 0; k < NS; k++) if (smA[k] > smA[b]) b = k;
      cur = b; s3->s = SS[cur]; s3->t = TT[cur];
      continue;
    }
    if (target == cur) continue;
    // switch with carry: resident blocks of the live cache, oldest first
    res_t *res = malloc(sizeof(res_t) * (mn + 1)); int64_t nr = 0;
    for (int64_t j = 0; j < mn; j++) {
      int in;
      if (cur < NS) in = map_get(&s3->idx, mid[j]) >= 0;
      else { req->obj_id = mid[j]; in = other->find(other, req, false) != NULL; }
      if (in) res[nr++] = (res_t){mid[j], meta[j].last};
    }
    qsort(res, nr, sizeof(res_t), by_last);
    if (target < NS) {
      s3_t *n2 = malloc(sizeof(s3_t)); s3_init(n2, cap, SS[target], TT[target]);
      for (int64_t q = 0; q < nr; q++) {
        s3_get(n2, res[q].id);
        if (meta[map_get(&mi, res[q].id)].cnt_prev >= 2) s3_get(n2, res[q].id);
      }
      if (other) { other->cache_free(other); other = NULL; }
      s3 = n2;
    } else {
      cache_t *n2 = make_other(target - NS, cap);
      for (int64_t q = 0; q < nr; q++) {
        req->obj_id = res[q].id;
        n2->insert(n2, req);
        if (meta[map_get(&mi, res[q].id)].cnt_prev >= 2) n2->get(n2, req);
      }
      if (other) other->cache_free(other);
      other = n2;
    }
    free(res);
    cur = target; switches++;
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) {
    if (plan[w] < NS) printf("%cS3FIFO(%g,%d)", w ? '>' : ' ', SS[plan[w]], TT[plan[w]]);
    else printf("%c%s", w ? '>' : ' ', ONAME[plan[w] - NS]);
  }
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\ntime_s %.4f\nreq %ld\nfamily_switches %d\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9,
         (long)n, switches);
  return 0;
}

int main(int argc, char **argv) {
  const char *trace = NULL;
  uint64_t cap = 0;
  int64_t window = 500000, nwin = 24;
  double rate = 0.05, alpha = 0.3, margin = 0.0, s0 = 0.1;
  int t0 = 2, stat = 0, hybrid = 0;
  double palpha = 0.3, pmargin = 0.5;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { stat = 1; s0 = atof(argv[++i]); t0 = atoi(argv[++i]); }
    else if (!strcmp(argv[i], "--hybrid")) hybrid = 1;
    else if (!strcmp(argv[i], "--wider")) {  // 32 settings: s in {0.005,...,0.6} x t in {1,2,3,4}; frequencies stop at 3, so t = 4 never promotes from the small queue (only ghost hits reach the main queue)
      const double sv[8] = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6};
      NSET = 0;
      for (int a = 0; a < 8; a++) for (int b = 1; b <= 4; b++) { SS[NSET] = sv[a]; TT[NSET] = b; NSET++; }
    }
    else if (!strcmp(argv[i], "--wide")) {
      const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
      NSET = 0;
      for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) { SS[NSET] = sv[a]; TT[NSET] = b; NSET++; }
    }
    else if (!strcmp(argv[i], "--palpha")) palpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--pmargin")) pmargin = atof(argv[++i]);
    else if (!strcmp(argv[i], "--hashpower")) HP = atoi(argv[++i]);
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
  if (hybrid) return hybrid_main(ids, n, window, nwin, cap, rate, alpha, palpha, pmargin);

  s3_t live; s3_init(&live, cap, s0, t0);
  int cur = 0;  // index of (0.1, 2)
  for (int k = 0; k < NSET; k++) if (SS[k] == 0.1 && TT[k] == 2) cur = k;
  double eff = rate < 50.0 / cap ? 50.0 / cap : rate;
  uint64_t mcap = (uint64_t)(cap * eff + 0.5); if (mcap < 50) mcap = 50;
  s3_t sh[NSMAX];
  if (!stat) for (int k = 0; k < NSET; k++) s3_init(&sh[k], mcap, SS[k], TT[k]);
  double sm[NSMAX] = {0};
  int *plan = calloc(nwin, sizeof(int));
  double *hr = calloc(nwin, sizeof(double));
  struct timespec a0, a1;
  clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, sh_h[NSMAX] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += s3_get(&live, ids[i]);
      if (!stat && sampled(ids[i], eff)) {
        ns++;
        for (int k = 0; k < NSET; k++) sh_h[k] += s3_get(&sh[k], ids[i]);
      }
    }
    hr[w] = (double)h / window;
    if (!stat && ns) {
      int best = cur;
      for (int k = 0; k < NSET; k++) {
        double r = (double)sh_h[k] / ns;
        sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k];
      }
      for (int k = 0; k < NSET; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = SS[cur]; live.t = TT[cur]; }  // in place
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%g,%d", w ? '>' : ' ', stat ? s0 : SS[plan[w]], stat ? t0 : TT[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("\ntime_s %.4f\nreq %ld\nmaxrss_kb %ld\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n,
         ru.ru_maxrss);
  return 0;
}
