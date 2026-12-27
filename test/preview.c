/* Render the OLED animations on a PC: preview model.bin tok512.bin "prompt" frames.bin [ms_per_token]
   Runs the real model and firmware/PocketLLM/ui.h against u8g2 with no display attached, on a
   simulated clock, and writes every frame (uint32 time in ms, then 128x64 bytes of 0 or 1).
   test/preview.py turns frames.bin into a GIF. Build (from the project folder):
   zig cc -O1 -DU8G2_16BIT -I<U8g2>/src -I<U8g2>/src/clib -o preview.exe test/preview.c <U8g2>/src/clib/*.c */
#include "../firmware/PocketLLM/llm.h"
#include "../firmware/PocketLLM/ui.h"

static u8g2_t u;
static Ui ui;
static FILE *out;
static unsigned long now, last_frame, ms_per_token = 60;
static int punchline;

static uint8_t no_display(u8x8_t *x, uint8_t m, uint8_t a, void *p) { (void)x; (void)m; (void)a; (void)p; return 1; }
static uint8_t *slurp(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *b = (uint8_t *)malloc(n); if (fread(b, 1, n, f) != (size_t)n) exit(1); fclose(f); return b;
}
static void frame(void) {  /* like the sketch: draw, "send", and record */
  ui_draw(&ui, &u, now);
  uint8_t *buf = u8g2_GetBufferPtr(&u), px[128 * 64];
  for (int y = 0; y < 64; y++) for (int x = 0; x < 128; x++) px[y * 128 + x] = (buf[(y / 8) * 128 + x] >> (y % 8)) & 1;
  uint32_t t = (uint32_t)now; fwrite(&t, 4, 1, out); fwrite(px, 1, sizeof px, out);
  now += 25;  /* sending a frame over 400 kHz I2C */
  last_frame = now;
}
static void show(UiPhase p) { ui_phase(&ui, p, now); frame(); }
static void play(unsigned long ms) { for (unsigned long t = now; now - t < ms;) frame(); }
static void hold(unsigned long ms) { now += ms; }

static void emit(const char *piece, void *ctx) {
  (void)ctx; fputs(piece, stdout);
  now += ms_per_token;
  const char *nl = strchr(piece, '\n');
  if (nl && !punchline) {
    punchline = 1;
    char head[32]; snprintf(head, sizeof head, "%.*s", (int)(nl - piece), piece);
    ui_add(&ui, head); show(UI_WAIT); play(UI_WAIT_MS); ui_phase(&ui, UI_PUNCH, now);
    piece = nl + 1;
  }
  ui_add(&ui, piece);
  if (now - last_frame >= 30) frame();
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: preview model.bin tok.bin prompt frames.bin [ms_per_token]\n"); return 1; }
  if (argc > 5) ms_per_token = atoi(argv[5]);
  static Llm m;
  if (llm_init(&m, slurp(argv[1]), slurp(argv[2]), 0)) return 1;
  m.rng = 7;
  u8g2_Setup_ssd1306_128x64_noname_f(&u, U8G2_R0, no_display, no_display);
  out = fopen(argv[4], "wb");
  show(UI_SPLASH); play(UI_SPLASH_MS);
  show(UI_IDLE); play(4000);
  show(UI_SETUP);
  llm_generate(&m, argv[3], m.c.seq_len, 0.7f, 0.9f, emit, 0);
  frame();
  show(UI_LAUGH); play(UI_LAUGH_MS);
  show(UI_DONE); hold(2500); frame();
  fclose(out);
  return 0;
}
