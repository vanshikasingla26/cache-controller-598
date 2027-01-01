// In-place tuning inside CacheLib: Meta's cache library, its 2Q policy (MM2Q, an Lru2QAllocator pool), re-tuned while
// it serves requests with CacheAllocator::overridePoolConfig.
//
// The live cache stores 4000-byte values (copied in on a miss, copied out on a hit) under 8-byte keys. With --tune,
// 9 miniature CacheLib caches (each a separate Lru2QAllocator) run the hot/cold queue splits below on a hash sample of
// the keys; at each window end the live pool moves to the split whose smoothed (EWMA 0.3) sample hit rate is best.
// CacheLib's default split is hot 30% / cold 30%. LRU refresh time is 0, so every hit counts as an access.
//   mm2q_tune --ids FILE --bytes B [--tune] [--rate r] [--window W]
// FILE holds raw uint64 keys (native/dump_ids). Output: plan, hr per window, items held, time_s.
#include <cachelib/allocator/CacheAllocator.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using Cache = facebook::cachelib::Lru2QAllocator;
using MMConfig = Cache::MMConfig;
using facebook::cachelib::PoolId;

static const size_t VS = 4000;
static const int NS = 9;
static const int HOT[NS] = {10, 10, 10, 30, 30, 30, 60, 60, 80};
static const int COLD[NS] = {10, 30, 60, 10, 30, 60, 10, 30, 10};

static MMConfig mm(int hot, int cold) {
  return MMConfig(0 /*lru refresh time*/, 0.0, false /*update on write*/, true /*update on read*/, false, true,
                  hot, cold, 0, false);
}

struct Inst {
  std::unique_ptr<Cache> c;
  PoolId pid;
};

static Inst make(size_t bytes, int hot, int cold) {
  Cache::Config cfg;
  cfg.setCacheSize(bytes).setCacheName("mm2q").setAccessConfig({22, 12});
  cfg.validate();
  Inst in;
  in.c = std::make_unique<Cache>(cfg);
  in.pid = in.c->addPool("p", in.c->getCacheMemoryStats().ramCacheSize, {}, mm(hot, cold));
  return in;
}

static std::vector<char> src(VS, 'x');
static char outbuf[VS];

static int get(Inst& in, uint64_t key) {
  folly::StringPiece k(reinterpret_cast<const char*>(&key), sizeof(key));
  auto h = in.c->find(k);
  if (h) {
    std::memcpy(outbuf, h->getMemory(), VS);
    return 1;
  }
  auto a = in.c->allocate(in.pid, k, VS);
  if (a) {
    std::memcpy(a->getMemory(), src.data(), VS);
    in.c->insertOrReplace(a);
  }
  return 0;
}

static inline bool sampled(uint64_t id, double rate) {
  uint64_t h = (id * 0x9E3779B97F4A7C15ULL) >> 40;
  return (h % 10000ULL) < (uint64_t)(rate * 10000);
}

int main(int argc, char** argv) {
  const char* idf = nullptr;
  size_t bytes = 0;
  bool tune = false;
  double rate = 0.05, alpha = 0.3;
  int64_t window = 500000;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--ids")) idf = argv[++i];
    else if (!strcmp(argv[i], "--bytes")) bytes = strtoull(argv[++i], nullptr, 10);
    else if (!strcmp(argv[i], "--tune")) tune = true;
    else if (!strcmp(argv[i], "--rate")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--window")) window = atoll(argv[++i]);
  }
  if (!idf || !bytes) { fprintf(stderr, "usage: --ids FILE --bytes B [--tune]\n"); return 1; }
  FILE* f = fopen(idf, "rb");
  fseek(f, 0, SEEK_END);
  int64_t n = ftell(f) / 8;
  fseek(f, 0, SEEK_SET);
  std::vector<uint64_t> ids(n);
  if (fread(ids.data(), 8, n, f) != (size_t)n) return 1;
  fclose(f);
  int64_t nwin = n / window;

  int cur = 4;  // hot 30 / cold 30
  Inst live = make(bytes, HOT[cur], COLD[cur]);
  std::vector<Inst> sh;
  // at least 64 MB per shadow (CacheLib needs a few 4 MB slabs), but never larger than the live cache: below 64 MB the
  // shadows are full copies (sample rate 1) of the live cache's size, so each one models the cache it is meant to model
  size_t sbytes = std::max<size_t>((size_t)(bytes * rate), std::min<size_t>(bytes, (size_t)64 << 20));
  double srate = std::min(1.0, (double)sbytes / bytes);  // sample rate matched to the shadow size
  if (tune) for (int k = 0; k < NS; k++) sh.push_back(make(sbytes, HOT[k], COLD[k]));
  double sm[NS] = {0};
  std::vector<int> plan(nwin);
  std::vector<double> hr(nwin);
  auto t0 = std::chrono::steady_clock::now();
  for (int64_t w = 0; w < nwin; w++) {
    plan[w] = cur;
    int64_t h = 0, ns = 0, shh[NS] = {0};
    for (int64_t i = w * window; i < (w + 1) * window; i++) {
      h += get(live, ids[i]);
      if (tune && sampled(ids[i], srate)) {
        ns++;
        for (int k = 0; k < NS; k++) shh[k] += get(sh[k], ids[i]);
      }
    }
    hr[w] = (double)h / window;
    if (tune && ns) {
      int best = cur;
      for (int k = 0; k < NS; k++) {
        double r = (double)shh[k] / ns;
        sm[k] = w == 0 ? r : alpha * r + (1 - alpha) * sm[k];
      }
      for (int k = 0; k < NS; k++) if (sm[k] > sm[best]) best = k;
      if (best != cur) {
        cur = best;
        live.c->overridePoolConfig(live.pid, mm(HOT[cur], COLD[cur]));
      }
    }
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("plan");
  for (int64_t w = 0; w < nwin; w++) printf("%c%d/%d", w ? '>' : ' ', HOT[plan[w]], COLD[plan[w]]);
  printf("\nhr");
  for (int64_t w = 0; w < nwin; w++) printf(" %.10f", hr[w]);
  printf("\nitems %lu\nshadow_rate %.4f\ntime_s %.3f\nreq %ld\n",
         (unsigned long)live.c->getPoolStats(live.pid).numItems(), srate, secs, (long)n);
  return 0;
}
