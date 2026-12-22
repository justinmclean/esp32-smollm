// SmolLM2-135M (huggingface.co/HuggingFaceTB/SmolLM2-135M, Apache 2.0) on the M5Stack CoreS3 SE.
//
// Flash holds the tokeniser, the norms and the attention of layers 0-26 (core.bin, in the
// "model" partition). The card holds the rest, in /sd/models/smollm (tools/export.py):
//   attn.bin     attention of layers 27-29, read into PSRAM once at start
//   experts.bin  the 30 feed-forward blocks, read for every token
//   head.bin     the output head in 48 chunks of 1,024 rows, read for every token that needs
//                logits (not the prompt's tokens, except its last)
//   embed.bin    one 512-byte row a token
//
// A token always needs the same things in the same order, so a reader task on core 0 streams
// them, block 0 to 29 then head chunk 0 to 47, into a ring of PSRAM buffers while core 1 runs
// the maths (runtime/moe.h) on the ones already read.
//
// Serial: type a prompt (Enter) for 8 tokens of greedy text, or "gen N prompt". "put" and
// "stat" are tools/sd_upload.py's. Tap the screen to stop after the current token.
#include <M5Unified.h>
#include <SPI.h>
#include <SD.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "moe.h"
#include "moe_s3.h"
#include "moe_tok.h"

static const int CTX = 256, MAX_BUFS = 4;
static const char *DIR_ = "/sd/models/smollm";
static const size_t CHUNK = 65536;

static MoeModel model;
static MoeTok tok;
static MoeState st;
static bool modelOk, sdOk, filesOk;
static int expertFd = -1, headFd = -1, embedFd = -1;

// ---- the reader ------------------------------------------------------------------------------
static uint8_t *bufs[MAX_BUFS];
static int nBufs;
static SemaphoreHandle_t freeSlots, filled, jobReady, embedDone, cardBus;
static volatile int jobToken, jobItems;                  // this token's: id, blocks + chunks to read
static uint8_t embedRow[512];
static int consumed;                                     // items handed out this token
static volatile bool readFailed;
static int64_t waitUs;                                   // core 1's time waiting on the card

static bool readAt(int fd, off_t off, uint8_t *dst, size_t n) {
  xSemaphoreTake(cardBus, portMAX_DELAY);
  bool ok = lseek(fd, off, SEEK_SET) == off;
  xSemaphoreGive(cardBus);
  for (size_t done = 0; ok && done < n;) {
    xSemaphoreTake(cardBus, portMAX_DELAY);              // the screen shares the bus
    ssize_t r = read(fd, dst + done, min(CHUNK, n - done));
    xSemaphoreGive(cardBus);
    ok = r > 0;
    done += ok ? r : 0;
    vTaskDelay(1);   // the SD driver busy-waits: let core 0's idle task run, or its watchdog fires
  }
  return ok;
}

static void readerTask(void *) {
  size_t chunkBytes = moe_head_chunk_bytes(&model), chunkStride = moe_stride(chunkBytes);
  for (;;) {
    xSemaphoreTake(jobReady, portMAX_DELAY);
    if (!readAt(embedFd, (off_t)jobToken * model.sd_embed_stride, embedRow, moe_embed_row_bytes(&model))) readFailed = true;
    xSemaphoreGive(embedDone);
    for (int i = 0; i < jobItems; i++) {
      xSemaphoreTake(freeSlots, portMAX_DELAY);
      uint8_t *dst = bufs[i % nBufs];
      bool ok = i < model.n_layers
                    ? readAt(expertFd, (off_t)i * model.sd_expert_stride, dst, model.expert_bytes)
                    : readAt(headFd, (off_t)(i - model.n_layers) * chunkStride, dst, chunkBytes);
      if (!ok) readFailed = true;                        // the maths goes on with stale weights
      xSemaphoreGive(filled);
    }
  }
}

static const uint8_t *nextItem() {
  int64_t t0 = esp_timer_get_time();
  xSemaphoreTake(filled, portMAX_DELAY);
  waitUs += esp_timer_get_time() - t0;
  return bufs[consumed % nBufs];
}
static void doneItem() { consumed++; xSemaphoreGive(freeSlots); }

static bool wantLogits;                                  // set before each moe_forward_ex
static void getEmbed(void *, int token, uint8_t *row) {
  consumed = 0;
  jobToken = token;
  jobItems = model.n_layers + (wantLogits ? (int)(model.vocab / MOE_HEAD_ROWS) : 0);
  xSemaphoreGive(jobReady);
  int64_t t0 = esp_timer_get_time();
  xSemaphoreTake(embedDone, portMAX_DELAY);
  waitUs += esp_timer_get_time() - t0;
  memcpy(row, embedRow, moe_embed_row_bytes(&model));
}
static const uint8_t *getExpert(void *, int, int) { return nextItem(); }
static void release(void *, int, int) { doneItem(); }
static const uint8_t *getHead(void *, int) { return nextItem(); }
static void headDone(void *, int) { doneItem(); }

static bool vectorOk;
static void matvec4(const uint8_t *w, int rows, int cols, const float *x, float *y) {
  if (vectorOk) moe_s3_matvec4(w, rows, cols, x, y);
  else moe_matvec_q4(w, rows, cols, x, y);
}

// ---- the screen (Font0 at size 2: 12 x 16 pixels, 26 characters a line) -----------------------
static void status(const char *fmt, ...) {
  char s[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  Serial.println(s);
  xSemaphoreTake(cardBus, portMAX_DELAY);
  M5.Display.fillRect(0, 0, 320, 34, TFT_NAVY);
  M5.Display.setTextColor(TFT_WHITE, TFT_NAVY);
  M5.Display.setCursor(0, 1);
  M5.Display.print(s);                                   // at most 2 lines (52 characters)
  xSemaphoreGive(cardBus);
}

static int textX = 0, textY = 40;
static void showText(const char *s, int n, bool clear) {
  xSemaphoreTake(cardBus, portMAX_DELAY);
  if (clear) { M5.Display.fillRect(0, 36, 320, 204, TFT_BLACK); textX = 0; textY = 40; }
  M5.Display.setTextColor(TFT_WHITE, TFT_BLACK);
  M5.Display.setCursor(textX, textY);
  for (int i = 0; i < n; i++) {
    uint8_t c = (uint8_t)s[i];
    if (c == '\n') M5.Display.println();
    else if (c < 0x80) M5.Display.print((char)c);
    else if (c >= 0xC0) M5.Display.print('?');           // Font0 is ASCII only: one ? a character
  }
  textX = M5.Display.getCursorX();
  textY = M5.Display.getCursorY();
  xSemaphoreGive(cardBus);
}

// ---- generating ------------------------------------------------------------------------------
static int forward(int token, int pos, bool logits) {
  wantLogits = logits;
  moe_forward_ex(&model, &st, token, pos, logits);
  if (!logits) return -1;
  int best = 0;
  for (int v = 1; v < model.vocab; v++) if (st.logits[v] > st.logits[best]) best = v;
  return best;
}

static bool stopRequested() {
  M5.update();
  return M5.Touch.getCount() > 0;
}

static void generate(const char *prompt, int n) {
  static int ids[CTX];
  int np = moe_tok_encode(&tok, prompt, (int)strlen(prompt), ids, CTX / 2);
  if (np <= 0) { status("Prompt too long"); return; }
  Serial.printf("prompt: %d tokens:", np);
  for (int i = 0; i < np; i++) Serial.printf(" %d", ids[i]);
  Serial.println();
  showText(prompt, (int)strlen(prompt), true);
  readFailed = false;
  int64_t t0 = esp_timer_get_time();
  waitUs = 0;
  int pos = 0, cur = model.bos;
  for (int i = 0; i < np; i++) {                        // the prompt: no logits until its last token
    status("Reading the prompt: token %d of %d", i + 1, np);
    forward(cur, pos++, false);
    cur = ids[i];
  }
  double promptS = (esp_timer_get_time() - t0) / 1e6;
  Serial.printf("prompt: %.1f s, %.1f s a token, %.1f s of it waiting on the card\n", promptS, promptS / np, waitUs / 1e6);
  for (int g = 0; g < n && pos < CTX; g++) {
    status("Token %d of %d", g + 1, n);
    int64_t t1 = esp_timer_get_time();
    waitUs = 0;
    int best = forward(cur, pos++, true);
    double s = (esp_timer_get_time() - t1) / 1e6;
    Serial.printf("[token %d id %d top %.4f] %.1f s, %.1f s waiting on the card%s\n", pos - 1, best,
                  st.logits[best], s, waitUs / 1e6, readFailed ? ", A CARD READ FAILED" : "");
    if (best == model.eos) break;
    char piece[80];
    int len = moe_tok_piece(&tok, best, piece);
    Serial.write((const uint8_t *)piece, len);
    Serial.println();
    showText(piece, len, false);
    cur = best;
    if (stopRequested()) break;
  }
  double total = (esp_timer_get_time() - t0) / 1e6;
  status("Done: %d tokens in %.0f s. Type a prompt.", pos, total);
}

// ---- copying files onto the card over USB ----------------------------------------------------
// From firmware/esp32_tinymoe/src/main.cpp in github.com/justinmclean/esp32-ai (MIT).
// "put NAME SIZE CRC": "go", then 64 KB at a time, each answered with "ok BYTES"; at the end
// "done CRC" (moved into place) or "bad CRC" (left as NAME.tmp). NAME.crc keeps "SIZE CRC".
static const char *const NAMES[] = {"attn.bin", "experts.bin", "head.bin", "embed.bin"};
static uint32_t crcTable[256];
static uint32_t crc32(uint32_t c, const uint8_t *p, size_t n) {
  if (!crcTable[1])
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t r = i;
      for (int k = 0; k < 8; k++) r = r & 1 ? 0xEDB88320u ^ (r >> 1) : r >> 1;
      crcTable[i] = r;
    }
  c = ~c;
  while (n--) c = crcTable[(c ^ *p++) & 0xFF] ^ (c >> 8);
  return ~c;
}

static bool knownName(const char *n) {
  for (const char *k : NAMES) if (!strcmp(n, k)) return true;
  return false;
}

static void closeFiles() {
  for (int *fd : {&expertFd, &headFd, &embedFd}) if (*fd >= 0) { close(*fd); *fd = -1; }
  filesOk = false;
}

static void put(const char *args) {
  char name[32];
  unsigned long size, want;
  if (sscanf(args, "%31s %lu %lx", name, &size, &want) != 3 || !knownName(name)) { Serial.println("err usage"); return; }
  closeFiles();
  mkdir("/sd/models", 0777);
  mkdir(DIR_, 0777);
  char path[64], tmp[72], crcPath[72];
  snprintf(path, sizeof path, "%s/%s", DIR_, name);
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  snprintf(crcPath, sizeof crcPath, "%s.crc", path);
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  static uint8_t *buf;
  if (!buf) buf = (uint8_t *)heap_caps_malloc(65536, MALLOC_CAP_SPIRAM);
  if (fd < 0 || !buf) { Serial.println("err open"); return; }
  status("Receiving %s, %lu KB", name, size / 1024);
  Serial.println("go");
  uint32_t crc = 0;
  size_t done = 0;
  while (done < size) {
    size_t want_n = min((size_t)65536, (size_t)size - done), got = 0;
    uint32_t last = millis();
    while (got < want_n && millis() - last < 10000) {
      int a = Serial.available();
      if (a > 0) {
        got += Serial.readBytes(buf + got, min((size_t)a, want_n - got));
        last = millis();
      } else delay(1);
    }
    if (got < want_n) { close(fd); Serial.println("err timeout"); status("Upload timed out"); return; }
    xSemaphoreTake(cardBus, portMAX_DELAY);
    bool ok = write(fd, buf, got) == (ssize_t)got;
    xSemaphoreGive(cardBus);
    if (!ok) { close(fd); Serial.println("err write"); status("SD write failed"); return; }
    crc = crc32(crc, buf, got);
    done += got;
    Serial.printf("ok %u\n", (unsigned)done);
  }
  close(fd);
  if (crc != want) { Serial.printf("bad %08lx\n", (unsigned long)crc); status("%s: checksum wrong", name); return; }
  unlink(path);
  rename(tmp, path);
  FILE *f = fopen(crcPath, "w");
  if (f) { fprintf(f, "%lu %08lx\n", size, (unsigned long)crc); fclose(f); }
  Serial.printf("done %08lx\n", (unsigned long)crc);
  status("%s saved", name);
}

static void statFiles() {
  for (const char *n : NAMES) {
    char path[64], crcPath[72], line[48] = "";
    snprintf(path, sizeof path, "%s/%s", DIR_, n);
    snprintf(crcPath, sizeof crcPath, "%s.crc", path);
    struct stat s;
    long size = stat(path, &s) ? -1 : (long)s.st_size;
    FILE *f = fopen(crcPath, "r");
    if (f) { fgets(line, sizeof line, f); fclose(f); }
    line[strcspn(line, "\n")] = 0;
    Serial.printf("file %s %ld %s\n", n, size, line[0] ? line : "- -");
  }
  Serial.println("end");
}

// ---- start -----------------------------------------------------------------------------------
static void *ps(size_t n) { return heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM); }
static uint8_t *attnBuf;                                 // attn.bin, allocated at start

// Opens the card files and reads attn.bin into PSRAM (once). Returns false if any is missing.
static bool openFiles() {
  static bool attnLoaded;
  char path[64];
  int *fds[] = {&expertFd, &headFd, &embedFd};
  const char *names[] = {"experts.bin", "head.bin", "embed.bin"};
  for (int i = 0; i < 3; i++) {
    snprintf(path, sizeof path, "%s/%s", DIR_, names[i]);
    *fds[i] = open(path, O_RDONLY);
    if (*fds[i] < 0) { closeFiles(); return false; }
  }
  if (!attnLoaded) {
    int outside = 0;
    for (int l = 0; l < model.n_layers; l++) outside += !model.wq[l];
    size_t stride = moe_stride(moe_attn_bytes(&model));
    snprintf(path, sizeof path, "%s/attn.bin", DIR_);
    struct stat s;
    if (stat(path, &s) || (size_t)s.st_size != outside * stride) { closeFiles(); return false; }
    int fd = open(path, O_RDONLY);
    bool ok = fd >= 0 && readAt(fd, 0, attnBuf, outside * stride);
    if (fd >= 0) close(fd);
    if (!ok) { closeFiles(); return false; }
    for (int l = 0, i = 0; l < model.n_layers; l++)
      if (!model.wq[l]) moe_set_attn(&model, l, attnBuf + stride * i++);
    attnLoaded = true;
  }
  filesOk = true;
  return true;
}

void setup() {
  M5.begin();
  Serial.setRxBufferSize(65536 + 1024);                  // a whole upload chunk
  Serial.begin(115200);
  M5.Display.setFont(&fonts::Font0);
  M5.Display.setTextSize(2);
  M5.Display.setTextWrap(true);
  M5.Display.fillScreen(TFT_BLACK);
  cardBus = xSemaphoreCreateMutex();
  delay(1500);                                           // time to open the serial monitor
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  const void *base;
  esp_partition_mmap_handle_t h;
  modelOk = part && esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &base, &h) == ESP_OK &&
            moe_load(&model, (const uint8_t *)base) == 0 && moe_tok_load(&tok, model.tok) == 0 && !model.head;
  if (!modelOk) { status("No model in flash. Run pio run -t upload_model"); return; }
  if (moe_state_init(&st, &model, CTX, ps)) { status("Out of PSRAM"); modelOk = false; return; }
  int outside = 0;
  for (int l = 0; l < model.n_layers; l++) outside += !model.wq[l];
  attnBuf = (uint8_t *)ps(outside * moe_stride(moe_attn_bytes(&model)) + 16);
  vectorOk = moe_s3_selftest() == 0;
  st.matvec = matvec4;
  st.get_expert = getExpert;
  st.release = release;
  st.get_embed = getEmbed;
  st.get_head = getHead;
  st.head_done = headDone;
  size_t one = moe_stride(model.expert_bytes);
  for (nBufs = 0; nBufs < MAX_BUFS; nBufs++)
    if (heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) < one + 256 * 1024 || !(bufs[nBufs] = (uint8_t *)ps(one))) break;
  if (!attnBuf || nBufs < 2) { status("Not enough PSRAM: %d read buffers", nBufs); modelOk = false; return; }
  freeSlots = xSemaphoreCreateCounting(nBufs, nBufs);
  filled = xSemaphoreCreateCounting(MAX_BUFS, 0);
  jobReady = xSemaphoreCreateBinary();
  embedDone = xSemaphoreCreateBinary();
  SPI.begin(36, 35, 37, 4);                              // the card shares its bus with the screen
  for (int i = 0; i < 3 && !sdOk; i++) {                // after a reset mid-read the card can miss the first
    sdOk = SD.begin(4, SPI, 25000000, "/sd", 5, false);
    if (!sdOk) { SD.end(); delay(200); }
  }
  Serial.printf("setup: SD card %s\n", sdOk ? "mounted" : "not found");
  if (sdOk && !openFiles()) Serial.println("setup: card files missing; run tools/sd_upload.py");
  xTaskCreatePinnedToCore(readerTask, "sdread", 6144, nullptr, 5, nullptr, 0);
  Serial.printf("setup: %d layers, vocab %d, %d read buffers, vector kernels %s, PSRAM free %u KB\n",
                model.n_layers, model.vocab, nBufs, vectorOk ? "on" : "FAILED their self-test",
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
  if (!sdOk) status("No SD card");
  else if (!filesOk) status("No model files on the card. Run tools/sd_upload.py");
  else status("SmolLM2-135M ready. Type a prompt.");
}

void loop() {
  static char line[1024];
  static int len;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c != '\n') { if (len < (int)sizeof line - 1) line[len++] = c; continue; }
    line[len] = 0;
    len = 0;
    if (!strncmp(line, "put ", 4)) { if (sdOk) put(line + 4); else Serial.println("err no card"); }
    else if (!strcmp(line, "stat")) { if (sdOk) statFiles(); else Serial.println("err no card"); }
    else if (line[0] && modelOk) {
      if (!filesOk && !openFiles()) { status("No model files on the card"); continue; }
      int n = 8;
      const char *p = line;
      if (!strncmp(line, "gen ", 4)) {
        char *end;
        n = (int)strtol(line + 4, &end, 10);
        p = end + (*end == ' ');
      }
      generate(p, n);
    }
  }
  delay(5);
}
