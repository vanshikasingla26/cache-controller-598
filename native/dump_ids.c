// Writes the first N object IDs of a trace as raw little-endian uint64 (for tools not linked with libCacheSim).
//   dump_ids --trace F --out FILE [--nreq N]
#include <libCacheSim.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
  const char *trace = NULL, *out = NULL; int64_t nreq = 12000000;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--trace")) trace = argv[++i];
    else if (!strcmp(argv[i], "--out")) out = argv[++i];
    else if (!strcmp(argv[i], "--nreq")) nreq = atoll(argv[++i]);
  }
  if (!trace || !out) { fprintf(stderr, "usage: --trace F --out FILE [--nreq N]\n"); return 1; }
  reader_init_param_t rp = default_reader_init_params(); rp.ignore_obj_size = true; rp.cap_at_n_req = nreq;
  reader_t *rd = open_trace(trace, ORACLE_GENERAL_TRACE, &rp);
  request_t *req = new_request(); FILE *f = fopen(out, "wb"); int64_t n = 0;
  while (n < nreq && read_one_req(rd, req) == 0) { uint64_t id = req->obj_id; fwrite(&id, 8, 1, f); n++; }
  fclose(f); printf("req %ld\n", (long)n); return 0;
}
