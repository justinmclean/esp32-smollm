// One-block timing test for SmolLM2-135M on the M5Stack CoreS3 SE (PLAN.md, step 2).
// To run it: copy it over src/main.cpp. PLAN.md, step 2, has its results.
//
// Writes /sd/smollm-block.bin once: two feed-forward blocks in the board's 4-bit layout, at
// the stride tools/export.py uses, with made-up weights (the timing doesn't depend on them).
// Then times:
//   read   each block off the card into PSRAM, as TinyMoE reads: Arduino SD at 25 MHz,
//          POSIX read() 64 KB at a time
//   ffn    the block's three matrices (w1, w3: 1536 x 576, w2: 576 x 1536) with moe_s3.h's
//          vector matvec on this core, weights in PSRAM
//   attn   one layer's q, k, v, o (576 x 576, 192 x 576 twice, 576 x 576), weights in PSRAM
//   head   one 1,024-row chunk of the output head (1024 x 576), weights in PSRAM
// and works out a token: the card reads 30 blocks and 48 head chunks (60.8 MB); the maths
// runs 30 blocks, 30 attention layers and 48 head chunks (not counting attention over the
// cache, which is small for short texts).
// Runs at start; send "run" over serial or tap the screen to run it again.
#include <M5Unified.h>
#include <SPI.h>
#include <SD.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "moe.h"
#include "moe_s3.h"

static const int D = 576, F = 1536, KVD = 192, LAYERS = 30, HEAD_CHUNKS = 48;
static const char *PATH = "/sd/smollm-block.bin";
static const size_t CHUNK = 65536;
static const double CARD_MB_A_TOKEN = 60.777;     // sd/experts.bin + sd/head.bin, PLAN.md

static size_t ffnBytes() { return 2 * moe_q4_bytes(F, D) + moe_q4_bytes(D, F); }
static size_t stride() { return moe_stride(ffnBytes()); }

static uint8_t *block, *other;     // a block read off the card; attention and head weights
static float *x, *a, *b, *y, *logits;
static bool vectorOk;

// A 4-bit matrix in the board's layout: random codes, then fp16 scales of 1/64.
static uint8_t *fillQ4(uint8_t *p, int rows, int cols) {
  size_t codes = (size_t)rows * cols / 2, scales = (size_t)rows * cols / 32;
  esp_fill_random(p, codes);
  uint16_t *s = (uint16_t *)(p + codes);
  for (size_t i = 0; i < scales; i++) s[i] = 0x2400;
  return p + codes + 2 * scales;
}

static bool makeFile() {
  struct stat st;
  if (stat(PATH, &st) == 0 && (size_t)st.st_size == 2 * stride()) return true;
  Serial.printf("writing %s (%u bytes)\n", PATH, (unsigned)(2 * stride()));
  memset(block, 0, stride());
  fillQ4(fillQ4(fillQ4(block, F, D), F, D), D, F);
  int fd = open(PATH, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = true;
  for (int k = 0; k < 2 && ok; k++)
    for (size_t off = 0; off < stride() && ok; off += CHUNK) {
      size_t n = min(CHUNK, stride() - off);
      ok = write(fd, block + off, n) == (ssize_t)n;
    }
  close(fd);
  return ok;
}

// Block k off the card into block; returns microseconds, or -1.
static int64_t readBlock(int k) {
  int fd = open(PATH, O_RDONLY);
  if (fd < 0) return -1;
  int64_t t0 = esp_timer_get_time();
  bool ok = lseek(fd, (off_t)(k * stride()), SEEK_SET) == (off_t)(k * stride());
  for (size_t done = 0; ok && done < ffnBytes();) {
    ssize_t r = read(fd, block + done, min(CHUNK, ffnBytes() - done));
    ok = r > 0;
    done += ok ? r : 0;
  }
  int64_t us = esp_timer_get_time() - t0;
  close(fd);
  return ok ? us : -1;
}

static void matvec(const uint8_t *w, int rows, int cols, const float *in, float *out) {
  if (vectorOk) moe_s3_matvec4(w, rows, cols, in, out);
  else moe_matvec_q4(w, rows, cols, in, out);
}

static int64_t timeFfn() {
  int64_t t0 = esp_timer_get_time();
  const uint8_t *w1 = block, *w3 = w1 + moe_q4_bytes(F, D), *w2 = w3 + moe_q4_bytes(F, D);
  matvec(w1, F, D, x, a);
  matvec(w3, F, D, x, b);
  for (int i = 0; i < F; i++) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
  matvec(w2, D, F, a, y);
  return esp_timer_get_time() - t0;
}

static int64_t timeAttn() {
  const uint8_t *q = other, *k = q + moe_q4_bytes(D, D), *v = k + moe_q4_bytes(KVD, D), *o = v + moe_q4_bytes(KVD, D);
  int64_t t0 = esp_timer_get_time();
  matvec(q, D, D, x, a);
  matvec(k, KVD, D, x, b);
  matvec(v, KVD, D, x, b + KVD);
  matvec(o, D, D, a, y);
  return esp_timer_get_time() - t0;
}

static int64_t timeHead() {
  const uint8_t *h = other + 2 * moe_q4_bytes(D, D) + 2 * moe_q4_bytes(KVD, D);   // after the attention
  int64_t t0 = esp_timer_get_time();
  matvec(h, MOE_HEAD_ROWS, D, x, logits);
  return esp_timer_get_time() - t0;
}

static void show(const char *lines[], int n) {
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setCursor(0, 0);
  for (int i = 0; i < n; i++) M5.Display.println(lines[i]);
}

static void runAll() {
  const char *wait[] = {"SmolLM2 block test", "Testing..."};
  show(wait, 2);
  Serial.println("--- SmolLM2 block test ---");
  if (!makeFile()) { Serial.println("could not write the test file"); return; }
  double mb = ffnBytes() / 1e6;
  int64_t r0 = readBlock(0), r1 = readBlock(1);
  if (r0 < 0 || r1 < 0) { Serial.println("read failed"); return; }
  double readS = (r0 + r1) / 2e6, mbps = mb / readS;
  Serial.printf("read a block (%.3f MB): %.3f s and %.3f s, %.2f MB/s\n", mb, r0 / 1e6, r1 / 1e6, mbps);
  for (int i = 0; i < D; i++) x[i] = (float)(esp_random() % 2001) / 1000.0f - 1.0f;
  int64_t ffn = INT64_MAX, attn = INT64_MAX, head = INT64_MAX;
  for (int k = 0; k < 3; k++) {
    ffn = min(ffn, timeFfn());
    attn = min(attn, timeAttn());
    head = min(head, timeHead());
  }
  double maths = (LAYERS * (double)(ffn + attn) + HEAD_CHUNKS * (double)head) / 1e6;
  double card = CARD_MB_A_TOKEN / mbps;
  Serial.printf("ffn %.1f ms, attention %.1f ms, head chunk %.1f ms (%s)\n", ffn / 1e3, attn / 1e3, head / 1e3,
                vectorOk ? "vector" : "plain C");
  Serial.printf("a token: card %.1f s (%.1f MB), maths %.1f s on one core\n", card, CARD_MB_A_TOKEN, maths);
  Serial.println("--- done ---");

  static char l1[32], l2[32], l3[32], l4[32], l5[32], l6[32];
  snprintf(l1, sizeof l1, "read %.2f MB/s", mbps);
  snprintf(l2, sizeof l2, "ffn  %5.1f ms", ffn / 1e3);
  snprintf(l3, sizeof l3, "attn %5.1f ms", attn / 1e3);
  snprintf(l4, sizeof l4, "head %5.1f ms a chunk", head / 1e3);
  snprintf(l5, sizeof l5, "card  %5.1f s a token", card);
  snprintf(l6, sizeof l6, "maths %5.1f s a token", maths);
  const char *lines[] = {"SmolLM2 block test", l1, l2, l3, l4, l5, l6, "Tap to run again"};
  show(lines, 8);
}

void setup() {
  M5.begin();
  Serial.begin(115200);
  M5.Display.setFont(&fonts::Font0);
  M5.Display.setTextSize(2);                        // 12 x 16 pixels a character
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
  delay(1500);                                      // time to open the serial monitor
  block = (uint8_t *)heap_caps_aligned_alloc(16, moe_stride(2 * moe_q4_bytes(F, D) + moe_q4_bytes(D, F)), MALLOC_CAP_SPIRAM);
  other = (uint8_t *)heap_caps_aligned_alloc(16, 2 * moe_q4_bytes(D, D) + 2 * moe_q4_bytes(KVD, D) + moe_q4_bytes(MOE_HEAD_ROWS, D), MALLOC_CAP_SPIRAM);
  float *f = (float *)heap_caps_aligned_alloc(16, (D + 2 * F + D + MOE_HEAD_ROWS) * sizeof(float), MALLOC_CAP_INTERNAL);
  if (!block || !other || !f) { Serial.println("out of memory"); return; }
  x = f; a = x + D; b = a + F; y = b + F; logits = y + D;
  fillQ4(fillQ4(fillQ4(fillQ4(fillQ4(other, D, D), KVD, D), KVD, D), D, D), MOE_HEAD_ROWS, D);
  vectorOk = moe_s3_selftest() == 0;
  Serial.printf("vector kernels %s\n", vectorOk ? "pass their self-test" : "FAIL their self-test: plain C");
  SPI.begin(36, 35, 37, 4);                         // the card shares its bus with the screen
  if (!SD.begin(4, SPI, 25000000, "/sd", 5, false)) {
    Serial.println("no SD card");
    const char *l[] = {"SmolLM2 block test", "No SD card"};
    show(l, 2);
    return;
  }
  runAll();
}

void loop() {
  M5.update();
  if (M5.Touch.getCount() && M5.Touch.getDetail().wasPressed()) runAll();
  if (Serial.available()) {
    String s = Serial.readStringUntil('\n');
    s.trim();
    if (s == "run") runAll();
  }
  delay(10);
}
