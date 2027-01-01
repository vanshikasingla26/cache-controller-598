// W-TinyLFU whose window size can change while it runs, to test in-place tuning on a second policy.
//
// Window LRU of w x cache, main SLRU (probation + protected, protected = 80% of main), count-min sketch (4 rows,
// counters capped at 15, halved after 10 x cache increments). A block leaving the window enters the main cache if
// there is room, or if its sketch count beats the probation victim's; otherwise it is dropped.
// Modes (unit-size blocks):
//   --static w                    fixed window fraction
//   --shadows [--alpha a --margin m --rate r]
//                                 in-place tuning: 9 miniature shadows with window fractions WS[] on a hash sample,
//                                 the live window moves to the best (EWMA-smoothed) at each window end
//   --climb                       Caffeine's hill climber on the live cache: every period (10 x cache requests,
//                                 at least 10k) compare the hit rate with the previous period, keep or reverse the
//                                 direction, step starts at 6.25% of the cache and decays by 0.98 per period,
//                                 restarting when the hit rate moves by more than 5% (relative)
// Output: plan (window fraction at each window start), hr per window, time_s, req.
#include <libCacheSim.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { uint64_t *key; int32_t *val; uint8_t *used; uint64_t mask, n, tomb; } map_t;
static inline uint64_t hh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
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

enum { WIN = 0, PROB = 1, PROT = 2 };
typedef struct { uint64_t id; int32_t prev, next; uint8_t q; } node_t;
typedef struct { int32_t head, tail; int64_t len; } list_t;
typedef struct {
  uint64_t cap, wcap; node_t *nd; int32_t free_head; list_t L[3]; map_t idx;
  uint8_t *cm; uint64_t cmw, adds, reset_at;
} wt_t;

static void l_push(wt_t *c, int q, int32_t i) {
  node_t *n = &c->nd[i]; n->q = q; n->prev = -1; n->next = c->L[q].head;
  if (c->L[q].head >= 0) c->nd[c->L[q].head].prev = i; else c->L[q].tail = i;
  c->L[q].head = i; c->L[q].len++;
}
static void l_unlink(wt_t *c, int32_t i) {
  node_t *n = &c->nd[i]; int q = n->q;
  if (n->prev >= 0) c->nd[n->prev].next = n->next; else c->L[q].head = n->next;
  if (n->next >= 0) c->nd[n->next].prev = n->prev; else c->L[q].tail = n->prev;
  c->L[q].len--;
}
static void wt_setw(wt_t *c, double w) {
  c->wcap = (uint64_t)llround(w * c->cap); if (c->wcap < 1) c->wcap = 1; if (c->wcap >= c->cap) c->wcap = c->cap - 1;
}
static void wt_init(wt_t *c, uint64_t cap, double w) {
  memset(c, 0, sizeof *c);
  if (cap < 2) cap = 2;
  c->cap = cap; wt_setw(c, w);
  c->nd = malloc(sizeof(node_t) * (cap + 2));
  for (uint64_t i = 0; i < cap + 2; i++) c->nd[i].next = (int32_t)(i + 1 < cap + 2 ? i + 1 : -1);
  for (int q = 0; q < 3; q++) c->L[q] = (list_t){-1, -1, 0};
  map_init(&c->idx, cap);
  c->cmw = 16; while (c->cmw < cap) c->cmw <<= 1;
  c->cm = calloc(4 * c->cmw, 1);
  c->reset_at = 10 * cap;
}
static inline uint64_t cm_idx(wt_t *c, uint64_t id, int r) { return r * c->cmw + (hh(id + 0x9E3779B97F4A7C15ULL * (r + 1)) & (c->cmw - 1)); }
static int cm_est(wt_t *c, uint64_t id) {
  int m = 15;
  for (int r = 0; r < 4; r++) { int v = c->cm[cm_idx(c, id, r)]; if (v < m) m = v; }
  return m;
}
static void cm_add(wt_t *c, uint64_t id) {
  int m = cm_est(c, id);
  for (int r = 0; r < 4; r++) { uint8_t *p = &c->cm[cm_idx(c, id, r)]; if (*p == m && *p < 15) (*p)++; }  // conservative update
  if (++c->adds >= c->reset_at) { for (uint64_t i = 0; i < 4 * c->cmw; i++) c->cm[i] >>= 1; c->adds /= 2; }
}
static void drop(wt_t *c, int32_t i) { map_put(&c->idx, c->nd[i].id, -1); c->nd[i].next = c->free_head; c->free_head = i; }
static void balance(wt_t *c) {
  uint64_t mcap = c->cap - c->wcap, pcap = (uint64_t)(0.8 * mcap);
  while ((uint64_t)c->L[WIN].len > c->wcap) {  // window overflow: the window's LRU block competes for the main cache
    int32_t cand = c->L[WIN].tail; l_unlink(c, cand);
    if ((uint64_t)(c->L[PROB].len + c->L[PROT].len) < mcap) { l_push(c, PROB, cand); continue; }
    int32_t vic = c->L[PROB].len ? c->L[PROB].tail : c->L[PROT].tail;
    if (cm_est(c, c->nd[cand].id) > cm_est(c, c->nd[vic].id)) { l_unlink(c, vic); drop(c, vic); l_push(c, PROB, cand); }
    else drop(c, cand);
  }
  while ((uint64_t)(c->L[PROB].len + c->L[PROT].len) > mcap) {  // main shrank (window grew)
    int32_t vic = c->L[PROB].len ? c->L[PROB].tail : c->L[PROT].tail; l_unlink(c, vic); drop(c, vic);
  }
  while ((uint64_t)c->L[PROT].len > pcap) { int32_t d = c->L[PROT].tail; l_unlink(c, d); l_push(c, PROB, d); }
}
static int wt_get(wt_t *c, uint64_t id) {
  cm_add(c, id);
  int32_t i = map_get(&c->idx, id);
  if (i >= 0) {
    int q = c->nd[i].q; l_unlink(c, i);
    l_push(c, q == WIN ? WIN : PROT, i);
    if (q == PROB) balance(c);
    return 1;
  }
  i = c->free_head; c->free_head = c->nd[i].next;
  c->nd[i].id = id; l_push(c, WIN, i); map_put(&c->idx, id, i);
  balance(c);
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
  double w0 = 0.01, rate = 0.05, alpha = 0.3, margin = 0.0;
  int mode = 0;  // 0 static, 1 shadows, 2 climb
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--nwin")) nwin = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--static")) { mode = 0; w0 = atof(argv[++i]); }
    else if (!strcmp(argv[i], "--shadows")) mode = 1;
    else if (!strcmp(argv[i], "--climb")) mode = 2;
    else if (!strcmp(argv[i], "--static-all")) mode = 3;
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--alpha")) alpha = atof(argv[++i]);
    else if (!strcmp(argv[i], "--margin")) margin = atof(argv[++i]);
  }
  if (!trace || !cap) { fprintf(stderr, "usage: --trace F --cap N (--static w | --shadows | --climb)\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = window * nwin;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  int64_t n = 0; uint64_t *ids = malloc(8 * window * nwin);
  request_t *req = new_request();
  while (n < window * nwin && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);
  nwin = n / window;

  enum { NS = 9 };
  const double WS[NS] = {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8};
  if (mode == 3) {  // every grid window as a fixed W-TinyLFU, one pass; prints hr_<w> per window
    wt_t *cs = malloc(sizeof(wt_t) * NS);
    for (int k = 0; k < NS; k++) wt_init(&cs[k], cap, WS[k]);
    double *hw = calloc(NS * nwin, sizeof(double));
    for (int64_t w = 0; w < nwin; w++) {
      int64_t hk[NS] = {0};
      for (int64_t i = w * window; i < (w + 1) * window; i++) for (int k = 0; k < NS; k++) hk[k] += wt_get(&cs[k], ids[i]);
      for (int k = 0; k < NS; k++) hw[k * nwin + w] = (double)hk[k] / window;
    }
    for (int k = 0; k < NS; k++) { printf("hr_%g", WS[k]); for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hw[k * nwin + w]); printf("\n"); }
    return 0;
  }
  wt_t live; wt_init(&live, cap, w0);
  double wf = w0;
  wt_t sh[NS]; double sm[NS] = {0};
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  if (mode == 1) for (int k = 0; k < NS; k++) wt_init(&sh[k], mcap, WS[k]);
  int64_t period = 10 * (int64_t)cap; if (period < 10000) period = 10000;
  double prev_hr = -1, step = 0.0625, dir = 1; int64_t ph = 0, pn = 0;
  double *hr = calloc(nwin, sizeof(double)), *plan = calloc(nwin, sizeof(double));
  struct timespec a0, a1; clock_gettime(CLOCK_MONOTONIC, &a0);
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = wf;
    int64_t h = 0, ns = 0, shh[NS] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      int hit = wt_get(&live, ids[i]); h += hit;
      if (mode == 1 && sampled(ids[i], rate)) { ns++; for (int k = 0; k < NS; k++) shh[k] += wt_get(&sh[k], ids[i]); }
      if (mode == 2) {
        ph += hit; pn++;
        if (pn == period) {
          double r = (double)ph / pn;
          if (prev_hr >= 0) {
            if (r < prev_hr) dir = -dir;
            if (prev_hr > 0 && fabs(r - prev_hr) / prev_hr > 0.05) step = 0.0625; else step *= 0.98;
          }
          wf += dir * step; if (wf < 0.0) wf = 0.0; if (wf > 0.8) wf = 0.8;
          wt_setw(&live, wf); balance(&live);
          prev_hr = r; ph = pn = 0;
        }
      }
    }
    hr[w] = (double)h / window;
    if (mode == 1 && ns) {
      int cur = 0; for (int k = 0; k < NS; k++) if (fabs(WS[k] - wf) < 1e-9) cur = k;
      int best = cur;
      for (int k = 0; k < NS; k++) { double r = (double)shh[k] / ns; sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k]; }
      for (int k = 0; k < NS; k++) if (sm[k] > sm[best]) best = k;
      if ((sm[best] - sm[cur]) * 100 > margin) { wf = WS[best]; wt_setw(&live, wf); balance(&live); }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &a1);
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%.4g", w ? '>' : ' ', plan[w]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\ntime_s %.4f\nreq %ld\n", (a1.tv_sec - a0.tv_sec) + (a1.tv_nsec - a0.tv_nsec) / 1e9, (long)n);
  return 0;
}
