// Multi-threaded version of blockcache.c: threads take requests from the trace in order, one lock protects the cache
// metadata and the shadows, and disk reads happen outside the lock. A block being read is never evicted, and threads
// that hit it wait until it is ready. Window decisions are taken under the lock by the thread that starts a new window.
//   blockcache_mt --trace F --cap BLOCKS --backing FILE [--nreq N] [--threads T] [--tune] [--shadow-mode M]
// --shadow-mode one (default): shadows updated under the cache lock
//               separate: shadows have their own lock, taken after the cache lock is released
//               batched: each thread buffers its own sampled IDs and applies them under the shadow lock once it has
//                        64 and can take the lock without waiting, or when it has 256; samples still in a buffer at a
//                        window end count toward the next window (at most 256 per thread)
#define BLOCKCACHE_MT
#include "blockcache.c"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>

static s3_t live, sh[15];
static double SS[15]; static int TT[15];
static int cur = 7, tune = 0, nset = 15;
static double rate = 0.05, alpha = 0.3, margin = 0.0, sm[15];
static int64_t sh_h[15], sh_n;
static uint64_t *ids, nblk; static int64_t n, window;
static atomic_long next_req;
static atomic_int *ready;
static uint8_t *pool; static int fd;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER, smu = PTHREAD_MUTEX_INITIALIZER;
static int smode = 0;  // 0 one, 1 separate, 2 batched
#define BUFN 256
typedef struct { uint64_t id[BUFN]; int n; } sbuf_t;
static sbuf_t *bufs; static int nthr;
static void shadow_apply(const uint64_t *v, int k) {  // under smu (or mu in mode 0)
  for (int j = 0; j < k; j++) {
    sh_n++;
    for (int q = 0; q < nset; q++) { int hk; s3_access(&sh[q], v[j], &hk); sh_h[q] += hk; }
  }
}
static int *plan; static int64_t nw;
typedef struct { uint64_t hist[NB], hits, reads; double shadow_s; int tid; } tstat_t;

static void decide(int64_t w) {  // under the cache lock: end of window w-1
  if (smode) pthread_mutex_lock(&smu);
  if (tune && sh_n) {
    int best = cur;
    for (int k = 0; k < nset; k++) { double r = (double)sh_h[k] / sh_n; sm[k] = w == 1 ? r : alpha * r + (1 - alpha) * sm[k]; }
    for (int k = 0; k < nset; k++) if (sm[k] > sm[best]) best = k;
    if ((sm[best] - sm[cur]) * 100 > margin) { cur = best; live.s = SS[cur]; live.t = TT[cur]; }
  }
  memset(sh_h, 0, sizeof sh_h); sh_n = 0;
  if (smode) pthread_mutex_unlock(&smu);
  if (w < nw) plan[w] = cur;
}
static void *worker(void *arg) {
  tstat_t *st = arg;
  sbuf_t *mb = &bufs[st->tid];
  uint8_t *out; if (posix_memalign((void **)&out, BS, BS)) return NULL;
  for (;;) {
    int64_t i = atomic_fetch_add(&next_req, 1);
    if (i >= nw * window) break;
    double a = now();
    pthread_mutex_lock(&mu);
    if (i > 0 && i % window == 0) decide(i / window);
    int hit; int32_t slot = s3_access(&live, ids[i], &hit);
    if (!hit) { live.nd[slot].loading = 1; atomic_store(&ready[slot], 0); }
    int samp = tune && sampled(ids[i], rate);
    if (samp && smode == 0) {
      double b = now();
      shadow_apply(&ids[i], 1);
      st->shadow_s += now() - b;
    }
    pthread_mutex_unlock(&mu);
    if (samp && smode == 1) {
      double b = now();
      pthread_mutex_lock(&smu); shadow_apply(&ids[i], 1); pthread_mutex_unlock(&smu);
      st->shadow_s += now() - b;
    } else if (samp && smode == 2) {
      double b = now();
      mb->id[mb->n++] = ids[i];
      if (mb->n == BUFN) { pthread_mutex_lock(&smu); shadow_apply(mb->id, mb->n); mb->n = 0; pthread_mutex_unlock(&smu); }
      else if (mb->n >= 64 && pthread_mutex_trylock(&smu) == 0) { shadow_apply(mb->id, mb->n); mb->n = 0; pthread_mutex_unlock(&smu); }
      st->shadow_s += now() - b;
    }
    uint8_t *buf = pool + (uint64_t)slot * BS;
    if (!hit) {
      off_t off = (off_t)(hh(ids[i]) % nblk) * BS;
      if (pread(fd, buf, BS, off) != BS) { perror("pread"); exit(1); }
      pthread_mutex_lock(&mu); live.nd[slot].loading = 0; pthread_mutex_unlock(&mu);
      atomic_store(&ready[slot], 1);
      st->reads++;
    } else {
      while (!atomic_load(&ready[slot])) sched_yield();  // another thread is still reading this block
      st->hits++;
    }
    memcpy(out, buf, BS);
    st->hist[bucket((now() - a) * 1e9)]++;
  }
  return NULL;
}

int main(int argc, char **argv) {
  const char *trace = NULL, *backing = NULL;
  uint64_t cap = 0;
  int64_t nreq = 3000000; window = 500000;
  int nthreads = 1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--cap")) cap = strtoull(argv[++i], NULL, 10);
    else if (!strcmp(argv[i], "--backing")) backing = argv[++i];
    else if (!strcmp(argv[i], "--nreq")) nreq = atoll(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) nthreads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--tune")) tune = 1;
    else if (!strcmp(argv[i], "--shadow-mode")) { i++; smode = !strcmp(argv[i], "separate") ? 1 : !strcmp(argv[i], "batched") ? 2 : 0; }
  }
  if (!trace || !cap || !backing) { fprintf(stderr, "usage: --trace F --cap BLOCKS --backing FILE [--threads T] [--tune]\n"); return 1; }
  fd = open(backing, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open backing"); return 1; }
  struct stat stt; fstat(fd, &stt); nblk = stt.st_size / BS;
  reader_init_param_t rp = default_reader_init_params();
  rp.ignore_obj_size = true; rp.cap_at_n_req = nreq;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  ids = malloc(8 * nreq); n = 0;
  request_t *req = new_request();
  while (n < nreq && read_one_req(rd, req) == 0) ids[n++] = req->obj_id;
  close_trace(rd);
  if (posix_memalign((void **)&pool, BS, (cap + 2) * BS)) return 1;
  memset(pool, 0, (cap + 2) * BS);
  ready = calloc(cap + 2, sizeof(atomic_int));
  const double sv[5] = {0.01, 0.05, 0.1, 0.2, 0.4};
  for (int a = 0; a < 5; a++) for (int b = 1; b <= 3; b++) { SS[a * 3 + b - 1] = sv[a]; TT[a * 3 + b - 1] = b; }
  s3_init(&live, cap, 0.1, 2);
  uint64_t mcap = (uint64_t)(cap * rate + 0.5); if (mcap < 50) mcap = 50;
  if (tune) for (int k = 0; k < nset; k++) s3_init(&sh[k], mcap, SS[k], TT[k]);
  nw = n / window; plan = calloc(nw + 1, sizeof(int)); plan[0] = cur;
  pthread_t th[256]; tstat_t *st = calloc(nthreads, sizeof(tstat_t));
  nthr = nthreads; bufs = calloc(nthreads, sizeof(sbuf_t));
  for (int t = 0; t < nthreads; t++) st[t].tid = t;
  double T0 = now();
  for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, worker, &st[t]);
  for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
  double T = now() - T0;
  uint64_t hist[NB] = {0}, hits = 0, reads = 0; double shs = 0;
  for (int t = 0; t < nthreads; t++) { hits += st[t].hits; reads += st[t].reads; shs += st[t].shadow_s; for (int k = 0; k < NB; k++) hist[k] += st[t].hist[k]; }
  int64_t done = nw * window;
  printf("plan");
  for (int64_t w = 0; w < nw; w++) printf("%c%g,%d", w ? '>' : ' ', SS[plan[w]], TT[plan[w]]);
  printf("\nshadow_mode %d\nthreads %d\nreq %ld\nhit_ratio %.6f\ndisk_reads %lu\nwall_s %.3f\nreq_per_s %.0f\n", smode, nthreads, (long)done,
         (double)hits / done, (unsigned long)reads, T, done / T);
  printf("lat_p50_us %.2f\nlat_p90_us %.2f\nlat_p99_us %.2f\n", pct(hist, done, 0.5) / 1e3, pct(hist, done, 0.9) / 1e3,
         pct(hist, done, 0.99) / 1e3);
  printf("shadow_s %.3f\nshadow_ns_per_req %.1f\n", shs, shs / done * 1e9);
  return 0;
}
