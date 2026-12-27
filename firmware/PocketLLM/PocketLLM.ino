/* Pocket LLM: a one-million-parameter joke teller that runs on an ESP32.

   Made for an ESP32 DevKit V1 (ESP32-WROOM-32, no PSRAM). Also runs on other ESP32 and
   ESP32-S3 boards. Arduino IDE, Tools menu:
     Board: "ESP32 Dev Module" (or "ESP32S3 Dev Module" for an S3)
       Not "DOIT ESP32 DEVKIT V1": it has no Partition Scheme setting, so the sketch will not fit.
     Partition Scheme: "Huge APP (3MB No OTA/1MB SPIFFS)"   <- needed, the model is 1.1 MB
     PSRAM: "Disabled" on a DevKit V1

   Memory: the model remembers the joke so far in an attention cache of 1.25 KB per token.
   It was trained on jokes of up to 128 tokens, which takes 160 KB of the ESP32's free RAM.

   Use it: press the BOOT button for a joke, or type the start of one in the Serial Monitor
   (115200 baud, Newline) and press Enter, such as "Why did the cat". A 128x64 SSD1306 OLED
   on the board's I2C pins (DevKit V1: SDA = D21, SCL = D22) animates it: a face while it
   waits, the setup typed out, a pause, the punchline in bold, then a laugh. The animations
   are in ui.h. No display? Set USE_OLED to 0. */
#define USE_OLED 1
#define UI_WAIT_MS 1500  // comic timing before the punchline, in ms
#define JOKE_TOKENS 0  // 0 = as many as fit, up to the 128 the model was trained on

#include "llm.h"
#include "model_data.h"
#if USE_OLED
#include <U8g2lib.h>
#include <Wire.h>
#include "ui.h"
// Screen stays dark? Try 0x3D, printed on the back of some modules as 0x7A.
// Upside down? Change U8G2_R0 to U8G2_R2.
#define OLED_ADDRESS 0x3C
U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R0, U8X8_PIN_NONE);
static Ui ui;
static unsigned long last_frame;
static void frame() { ui_draw(&ui, oled.getU8g2(), millis()); oled.sendBuffer(); last_frame = millis(); }
static void show(UiPhase p) { ui_phase(&ui, p, millis()); frame(); }
static void play(unsigned long ms) { for (unsigned long t = millis(); millis() - t < ms;) frame(); }
#endif

const int BUTTON_PIN = 0;  // the BOOT button
const float TEMPERATURE = 0.7f, TOP_P = 0.9f;  // lower = safer, more repeated jokes; higher = wilder
const size_t RAM_RESERVE = 64 * 1024;  // left free for the rest of the model, Serial and the screen
const char *STARTS[] = {"Why did the", "What do you call a", "What did the", "How do you", "Why don't",
                        "What kind of", "Did you hear about the", "Where do", "I"};

static Llm m;
static bool punchline;        // past the setup yet?
static unsigned long paused;  // ms spent on comic timing, left out of the speed

void emit(const char *piece, void *ctx) {
  Serial.print(piece);
  const char *nl = strchr(piece, '\n');
  if (nl && !punchline) {  // the setup is done: a pause, then the punchline
    punchline = true;
    unsigned long t = millis();
#if USE_OLED
    char head[32];
    snprintf(head, sizeof head, "%.*s", (int)(nl - piece), piece);
    ui_add(&ui, head);
    show(UI_WAIT);
    play(UI_WAIT_MS);
    ui_phase(&ui, UI_PUNCH, millis());
    piece = nl + 1;
#else
    delay(UI_WAIT_MS);
#endif
    paused += millis() - t;
  }
#if USE_OLED
  ui_add(&ui, piece);
  if (millis() - last_frame >= 30) frame();  // about 30 frames a second at most, so the model keeps its speed
#endif
}

void joke(const char *prompt) {
  punchline = false;
  paused = 0;
  Serial.println();
#if USE_OLED
  show(UI_SETUP);
#endif
  unsigned long t = millis();
  int n = llm_generate(&m, prompt, m.c.seq_len, TEMPERATURE, TOP_P, emit, nullptr);
  float s = (millis() - t - paused) / 1000.0f;
  Serial.printf("\n[%d tokens in %.1f s: %.1f tokens per second, screen included]\n> ", n, s, n / s);
#if USE_OLED
  frame();  // the last word
  show(UI_LAUGH);
  play(UI_LAUGH_MS);
  show(UI_DONE);
#endif
}

void halt(const char *why) {
  Serial.println(why);
#if USE_OLED
  oled.clearBuffer();
  oled.setFont(u8g2_font_6x10_tf);
  oled.drawStr(0, 10, "Error:");
  oled.drawStr(0, 24, "see Serial Monitor");
  oled.drawStr(0, 38, "at 115200 baud");
  oled.sendBuffer();
#endif
  while (true) delay(1000);
}

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
#if USE_OLED
  oled.setI2CAddress(OLED_ADDRESS * 2);
  oled.setBusClock(400000);  // fast I2C: a full frame takes about 25 ms
  oled.begin();
  show(UI_SPLASH);
  play(UI_SPLASH_MS);
#else
  delay(1500);
#endif

  // how much joke memory: everything with PSRAM, otherwise what fits in normal RAM
  int tokens = JOKE_TOKENS;
  if (tokens == 0 && !psramFound()) {
    size_t free = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    tokens = free > RAM_RESERVE ? (free - RAM_RESERVE) / llm_cache_bytes_per_token(MODEL_BIN) : 0;
    if (tokens < 32) halt("Not enough free RAM for the model. Use a board with PSRAM.");
  }
  int e = llm_init(&m, MODEL_BIN, TOKENIZER_BIN, tokens);
  if (e == 1) halt("model_data.h does not hold a llama2.c version 2 model.");
  if (e == 2) halt("Out of memory while loading. Set JOKE_TOKENS to a smaller number, such as 64.");
  m.rng = ((unsigned long long)esp_random() << 32) | esp_random();

  Serial.printf("\nPocket LLM on %s: %d layers, width %d, %d-token vocabulary.\n",
                ESP.getChipModel(), m.c.n_layers, m.c.dim, m.c.vocab_size);
  Serial.printf("Joke memory: %d tokens (%s). Free RAM left: %u bytes.\n", m.c.seq_len,
                psramFound() ? "PSRAM" : "no PSRAM", (unsigned)ESP.getFreeHeap());
#if USE_OLED
  Serial.printf("OLED on SDA %d, SCL %d.\n", SDA, SCL);
  show(UI_IDLE);
#endif
  Serial.print("Press BOOT for a joke, or type the start of one and press Enter.\n> ");
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n'); line.trim();
    if (line.length()) joke(line.c_str());
  }
  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(50);
    while (digitalRead(BUTTON_PIN) == LOW) delay(10);
    joke(STARTS[esp_random() % (sizeof(STARTS) / sizeof(STARTS[0]))]);
  }
#if USE_OLED
  if (ui.phase == UI_IDLE && millis() - last_frame >= 40) frame();  // blink and look around
  if (ui.phase == UI_DONE && millis() - ui.since >= UI_DONE_MS) show(UI_IDLE);
#endif
}
