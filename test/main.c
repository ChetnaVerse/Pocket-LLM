/* PC check for firmware/PocketLLM/llm.h: main model.bin tok512.bin "prompt" [temperature] [max_tokens] */
#include <time.h>
#include "../firmware/PocketLLM/llm.h"
static uint8_t *slurp(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *b = (uint8_t *)malloc(n); if (fread(b, 1, n, f) != (size_t)n) exit(1); fclose(f); return b;
}
static void out(const char *s, void *ctx) { (void)ctx; fputs(s, stdout); }
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: main model.bin tok.bin prompt [temp] [max_tokens]\n"); return 1; }
  static Llm m;
  int e = llm_init(&m, slurp(argv[1]), slurp(argv[2]), argc > 5 ? atoi(argv[5]) : 0);
  if (e) { fprintf(stderr, "init failed %d\n", e); return 1; }
  m.rng = 42;
  clock_t t = clock();
  int n = llm_generate(&m, argv[3], 256, argc > 4 ? (float)atof(argv[4]) : 0.0f, 0.9f, out, 0);
  double s = (double)(clock() - t) / CLOCKS_PER_SEC;
  fprintf(stderr, "\n%d tokens, %.0f tok/s on this PC\n", n, n / s);
  return 0;
}
