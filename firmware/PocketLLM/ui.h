/* ui.h: the OLED screens and animations for a 0.96 inch 128x64 SSD1306.

   Plain C on top of the u8g2 C API, with the time passed in, so the same code runs on the
   ESP32 and in test/preview.c on a PC (which renders the frames to images).

   Layout: rows 0-15 are the header, rows 16-63 the body. On the common two-colour
   0.96 inch displays the header lands in the yellow strip and the body in the blue part. */
#pragma once
#include <string.h>
#include <stdio.h>
#include <clib/u8g2.h>

#define UI_SPLASH_MS 1400
#ifndef UI_WAIT_MS
#define UI_WAIT_MS 1500   /* comic timing before the punchline */
#endif
#define UI_LAUGH_MS 1800
#define UI_DONE_MS 30000  /* then back to the idle face, which also saves the OLED */
#define UI_BODY_Y 16
#define UI_BODY_H 48

typedef enum { UI_SPLASH, UI_IDLE, UI_SETUP, UI_WAIT, UI_PUNCH, UI_LAUGH, UI_DONE } UiPhase;

typedef struct {
  UiPhase phase;
  unsigned long since;  /* when this phase started, in ms */
  char setup[400], punch[400];
  int joke_no;
  float scroll;         /* body scroll in pixels, eased towards the newest line */
} Ui;

static void ui_phase(Ui *ui, UiPhase p, unsigned long now) {
  if (p == UI_SETUP) { ui->setup[0] = ui->punch[0] = 0; ui->joke_no++; }
  if (p == UI_SETUP || p == UI_PUNCH) ui->scroll = 0;
  ui->phase = p; ui->since = now;
}

/* add generated text to the setup or, after the pause, the punchline */
static void ui_add(Ui *ui, const char *piece) {
  char *dst = ui->phase == UI_PUNCH ? ui->punch : ui->setup;
  size_t n = strlen(dst);
  if (n == 0) while (*piece == ' ') piece++;
  for (; *piece && n < sizeof(ui->setup) - 1; piece++)
    if ((unsigned char)*piece >= 32 && (unsigned char)*piece < 127) dst[n++] = *piece;  /* fonts are ASCII */
  dst[n] = 0;
}

/* word-wrap t to w characters a line; long words are cut */
static int ui_wrap(const char *t, int w, char out[][32], int max) {
  int n = 0, cl = 0; char cur[32];
  while (*t && n < max) {
    while (*t == ' ') t++;
    const char *e = t; while (*e && *e != ' ') e++;
    int wl = (int)(e - t); if (wl > w) wl = w;
    if (wl == 0) break;
    if (cl && cl + 1 + wl > w) { cur[cl] = 0; strcpy(out[n++], cur); cl = 0; if (n == max) break; }
    if (cl) cur[cl++] = ' ';
    memcpy(cur + cl, t, wl); cl += wl;
    t = e;
  }
  if (cl && n < max) { cur[cl] = 0; strcpy(out[n++], cur); }
  return n;
}

/* three dots that bounce in turn: "working on it" */
static void ui_dots(u8g2_t *u, int x, int y, unsigned long now) {
  for (int i = 0; i < 3; i++) {
    int b = (int)((now / 90 + 6 - i * 2) % 6);
    u8g2_DrawDisc(u, x + i * 7, y - (b < 3 ? b : 6 - b), 2, U8G2_DRAW_ALL);
  }
}

static void ui_header(u8g2_t *u, const char *left, const char *right, int busy, unsigned long now) {
  u8g2_SetFont(u, u8g2_font_6x10_tf);
  u8g2_DrawStr(u, 0, 10, left);
  if (busy) ui_dots(u, 108, 8, now);
  else if (right) u8g2_DrawStr(u, 128 - u8g2_GetStrWidth(u, right), 10, right);
  u8g2_DrawHLine(u, 0, 13, 128);
}

/* the body text, scrolled smoothly so the newest line is always in view */
static void ui_body(Ui *ui, u8g2_t *u, const char *t, int bold, int cursor, unsigned long now) {
  static char lines[24][32];
  const uint8_t *font = bold ? u8g2_font_7x13B_tf : u8g2_font_6x10_tf;
  int w = bold ? 18 : 21, pitch = bold ? 15 : 11, cw = bold ? 7 : 6, asc = bold ? 11 : 9;
  int n = ui_wrap(t, w, lines, 24), visible = UI_BODY_H / pitch;
  float target = n > visible ? (float)((n - visible) * pitch) : 0;
  ui->scroll += (target - ui->scroll) * 0.4f;
  if (target - ui->scroll < 0.5f && target - ui->scroll > -0.5f) ui->scroll = target;
  u8g2_SetFont(u, font);
  u8g2_SetClipWindow(u, 0, UI_BODY_Y, 128, 64);
  int last_y = UI_BODY_Y + asc, last_x = 0;
  for (int i = 0; i < n; i++) {
    int y = UI_BODY_Y + asc + i * pitch - (int)ui->scroll;
    last_y = y; last_x = (int)strlen(lines[i]) * cw;
    if (y < UI_BODY_Y || y - asc > 64) continue;
    u8g2_DrawStr(u, 0, y, lines[i]);
  }
  if (cursor && (now / 300) % 2 == 0 && last_y >= UI_BODY_Y && last_y <= 64) {
    if (n && last_x + cw + 1 > 128) last_x = 128 - cw;  /* full line: blink at its end */
    u8g2_DrawBox(u, last_x + (n ? 1 : 0), last_y - asc + 2, cw - 1, asc - 1);
  }
  u8g2_SetMaxClipWindow(u);
}

/* a face: idle (blinks and glances around) or laughing (bounces) */
static void ui_face(u8g2_t *u, int cx, int cy, int laughing, unsigned long now) {
  if (laughing) {
    cy -= (now / 110) % 2 ? 0 : 3;
    for (int s = -1; s <= 1; s += 2) {  /* happy eyes: ^ ^ */
      int ex = cx + s * 20;
      for (int d = 0; d < 2; d++) {
        u8g2_DrawLine(u, ex - 7, cy - 4 + d, ex, cy - 11 + d);
        u8g2_DrawLine(u, ex, cy - 11 + d, ex + 7, cy - 4 + d);
      }
    }
    u8g2_DrawFilledEllipse(u, cx, cy, 15, 13, U8G2_DRAW_LOWER_LEFT | U8G2_DRAW_LOWER_RIGHT);
    u8g2_SetDrawColor(u, 0);  /* tongue line */
    u8g2_DrawHLine(u, cx - 6, cy + 7, 13);
    u8g2_SetDrawColor(u, 1);
  } else {
    unsigned long t = now % 7000;
    int blink = (now % 3500) < 130;
    int gx = t > 1500 && t < 2400 ? 4 : t > 4500 && t < 5400 ? -4 : 0;
    for (int s = -1; s <= 1; s += 2) {
      int ex = cx + s * 20 + gx;
      if (blink) u8g2_DrawBox(u, ex - 7, cy - 5, 14, 2);
      else u8g2_DrawRBox(u, ex - 7, cy - 13, 14, 16, 4);
    }
    u8g2_DrawEllipse(u, cx + gx / 2, cy + 6, 12, 6, U8G2_DRAW_LOWER_LEFT | U8G2_DRAW_LOWER_RIGHT);
    u8g2_DrawEllipse(u, cx + gx / 2, cy + 6, 12, 7, U8G2_DRAW_LOWER_LEFT | U8G2_DRAW_LOWER_RIGHT);
  }
}

/* draw the current frame into u's buffer; the caller sends it to the screen */
static void ui_draw(Ui *ui, u8g2_t *u, unsigned long now) {
  unsigned long dt = now - ui->since;
  char num[24];
  u8g2_ClearBuffer(u);
  u8g2_SetDrawColor(u, 1);
  switch (ui->phase) {
    case UI_SPLASH: {
      float k = dt >= UI_SPLASH_MS ? 1.0f : (float)dt / UI_SPLASH_MS;
      u8g2_SetFont(u, u8g2_font_7x13B_tf);
      const char *title = "POCKET LLM";
      int x = (128 - u8g2_GetStrWidth(u, title)) / 2;
      int drop = k < 0.3f ? (int)((0.3f - k) / 0.3f * 14) : 0;  /* title drops in */
      u8g2_DrawStr(u, x, 11 - drop, title);
      u8g2_SetFont(u, u8g2_font_6x10_tf);
      u8g2_DrawStr(u, 13, 32, "1M-parameter jokes");
      u8g2_DrawStr(u, 22, 43, "no cloud needed");
      u8g2_DrawFrame(u, 14, 52, 100, 8);
      u8g2_DrawBox(u, 16, 54, (int)(96 * k), 4);
      break;
    }
    case UI_IDLE:
      ui_header(u, "POCKET LLM", (now / 600) % 2 ? "BOOT >" : "BOOT", 0, now);
      ui_face(u, 64, 38, 0, now);
      break;
    case UI_SETUP:
      snprintf(num, sizeof num, "Joke #%d", ui->joke_no);
      ui_header(u, num, 0, 1, now);
      ui_body(ui, u, ui->setup, 0, 1, now);
      break;
    case UI_WAIT: {
      ui_header(u, "Wait for it", 0, 1, now);
      ui_body(ui, u, ui->setup, 0, 0, now);
      long wipe = (long)dt - (UI_WAIT_MS - 300);  /* last 300 ms: a bar wipes the body clear */
      if (wipe > 0) {
        int x = (int)(wipe * 128 / 300); if (x > 128) x = 128;
        u8g2_SetDrawColor(u, 0); u8g2_DrawBox(u, 0, UI_BODY_Y, x, UI_BODY_H);
        u8g2_SetDrawColor(u, 1); if (x < 126) u8g2_DrawBox(u, x, UI_BODY_Y, 3, UI_BODY_H);
      }
      break;
    }
    case UI_PUNCH:
      ui_header(u, "Punchline!", 0, 1, now);
      ui_body(ui, u, ui->punch, 1, 1, now);
      break;
    case UI_LAUGH:
      ui_header(u, (now / 250) % 2 ? "HA HA HA" : "  HA HA HA", 0, 0, now);
      ui_face(u, 64, 36, 1, now);
      break;
    case UI_DONE:
      snprintf(num, sizeof num, "#%d", ui->joke_no);
      ui_header(u, num, "BOOT: next", 0, now);
      ui_body(ui, u, ui->punch[0] ? ui->punch : ui->setup, ui->punch[0] != 0, 0, now);
      break;
  }
}
