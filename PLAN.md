# Plan: SmolLM2-135M on the CoreS3 SE, weights from the SD card

The working notes, kept as they were written on 20 December 2026. The plan comes first and the results after it, and some of the plan didn't survive them: the low-rank head and 3-bit weights were dropped. In the plan, sizes are worked out from the model's config; times are those sizes divided by the card speed already measured on this board.

## The card speed

About 1.9 MB/s, measured for TinyMoE (`esp32-ai/firmware/esp32_tinymoe`): Arduino's SD library at 25 MHz, POSIX `read()` in 64 KB chunks, on a reader task on the second core. The ESP-IDF SD SPI driver read about 10% faster, but once it mounted the card nothing more reached the screen (they share a bus), so the app keeps the Arduino driver. Stdio `fread` and Arduino `File` reads are much slower (about 0.9 MB/s, `esp32-ai/firmware/benchmarks/sd`) and are not used.

## The model

[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), Apache 2.0. Llama layout: 30 layers, width 576, 9 query heads and 3 key/value heads of 64, feed-forward 1,536, vocabulary 49,152, input embedding and output head shared, RoPE theta 100,000. 134.5M parameters.

| Part | Weights | 4-bit (fp16 scale per 32) | 3-bit |
|---|---|---|---|
| Attention, a layer | 0.88M | 0.50 MB | |
| Feed-forward, a layer | 2.65M | 1.49 MB | 1.16 MB |
| All 30 attention | 26.5M | 14.9 MB | |
| All 30 feed-forward | 79.6M | 44.8 MB | 34.8 MB |
| Embedding / output head | 28.3M | 15.9 MB | |
| Whole model | 134.5M | 75.6 MB | |

At 8 bits the model is 135 MB, about 71 s a token from the card, and the runtime has no 8-bit kernels. 4-bit is the format the existing runtime and its vector kernels already use, so the plan is 4-bit, with 3-bit feed-forward as an option, both checked for quality on the Mac first.

## Reuse, not new code

Parts of TinyMoE's runtime in `esp32-ai/runtime` can be reused:

- `moe.h` runs a Llama/Mixtral layout with grouped key/value heads. It was written for mixture-of-experts models; SmolLM2 has no experts, so its feed-forward blocks go where that code expects experts, with a router that always picks the one block (as for the TinyMoE dense model). The feed-forward blocks come off the card through a callback, read by a task on the other core while this one computes.
- `moe_s3.h` and `moe_s3_dot.S`: the 4-bit and 3-bit vector kernels. The `wide` build (`MOE_S3_MAX_COLS=2048`) covers a 1,536 input.
- An int8 attention cache, a low-rank output head (score every token with a small copy, then only the best K with the real rows), input embedding rows read from the card one at a time (about 1 ms each).
- `moe_tok.h` with byte-level BPE (GPT-2 style, from `research/cardmoe/board_export.py`), which is what SmolLM2 uses. ASCII prompts only.
- `research/tinymoe/export.py`: Hugging Face safetensors in; `core.bin` (flash), `sd/experts.bin`, `sd/embed.bin` and golden files out; `runtime/host_verify` checks the C against PyTorch on the Mac.

The app copies those files into `firmware/src` with `LICENSE-esp32-ai`, as Recipe Maker does with `llm.h`.

Outside prior work: ESP32 ports of llama2.c (260K to 28.9M parameters) keep their weights in flash or PSRAM; none streams from an SD card that I found. The TinyMoE article (Running a 100M-parameter model on a $50 microcontroller, off its SD card) is the nearest: 100M parameters with most of them on the card.

## Where everything lives

Flash has one 15.07 MB model partition (`0xE60000`, as TinyMoE). PSRAM is 8 MB.

| Where | What | Size |
|---|---|---|
| Flash | low-rank head A, rank 64 | 1.8 MB |
| Flash | tokeniser, norms, header | about 0.8 MB |
| Flash | attention for 25 of the 30 layers | 12.4 MB |
| PSRAM | attention cache, int8, 256 tokens | 3.1 MB |
| PSRAM | two feed-forward buffers (one being read, one being used) | 3.0 MB |
| PSRAM | head B, activations, spare | under 1 MB |
| Card | 30 feed-forward blocks | 44.8 MB (3-bit: 34.8 MB) |
| Card | attention for the other 5 layers | 2.5 MB |
| Card | embedding rows, also the head's exact rows | 15.9 MB, about 40 rows read a token |

## Seconds a token (card time only, at 1.9 MB/s)

| Layout | Read a token | Time |
|---|---|---|
| Everything 4-bit on the card | 75.6 MB | about 40 s |
| Attention in flash where it fits, full head read from the card | 61.7 MB | about 32 s |
| Plan above: low-rank head, 4-bit feed-forward | 47.3 MB | about 25 s |
| Plan above with 3-bit feed-forward | 37.3 MB | about 20 s |

The maths runs on one core while the other reads, so a token takes the card time if the maths keeps up. Whether it does is the first thing measured on the board.

## Runtime changes

1. `MOE_MAX_LAYERS` from 16 to 32.
2. Let a layer's attention sit on the card in front of its feed-forward block, read in the same pass.
3. The low-rank head's exact rows come from the card through the embedding callback (the head and the embedding are the same matrix), not from flash.
4. Check RoPE (not interleaved) and the tokeniser against Hugging Face with `host_verify` before anything touches the board.

## Steps, each reported before the next

1. **Mac only:** `tools/export.py`, adapted from `research/tinymoe/export.py`. Loss on held-out text for bf16, 4-bit, 4-bit with 3-bit feed-forward, and the low-rank head at a few ranks and K. `host_verify` passes on the golden files.
2. **Board, smallest test:** read one 1.49 MB feed-forward block from the card and run it, timing both. Expect about 0.8 s to read it.
3. **Board, whole model:** copy the three files onto the card (`tools/sd_upload.py` over USB, or in the Mac's card reader), flash `core.bin` and the app, check the first tokens against the golden file.
4. **Screen:** prompt by tap, each word as it arrives, with its seconds.

## Step 1 results so far (Mac, 20 December 2026)

- `tools/convert.py` renames SmolLM2's weights to the names TinyMoE's code reads: each layer's feed-forward block goes where that code expects an expert, with a router that always picks it. SmolLM2 itself has no experts. `tools/check_reference.py`: `tools/mixtral.py` on it matches Hugging Face's Llama code to 1.4e-4 in the logits, same top token at all 256 positions.
- `tools/quality.py`, loss in nats a token on 4 x 512 tokens of WikiText:

| Rounding | Loss |
|---|---|
| float | 2.941 |
| 4-bit attention only | 2.993 |
| 4-bit feed-forward only | 3.123 |
| 4-bit embedding only | 2.946 |
| 4-bit head only | 3.072 |
| 3-bit feed-forward only | 5.015 |
| everything 4-bit, int8 cache and inputs (1 x 256 tokens) | 3.293, against 2.933 float on the same text |

- The int8 attention cache and int8 matrix inputs cost under 0.01.
- 3-bit feed-forward is not usable without training through the rounding, as TinyMoE's dense model was.
- The low-rank head does not work on SmolLM2: at rank 64 to 128, keeping 256 to 1,024 tokens, the kept tokens never held all of the top 40, and 38% to 59% of the top-40 probability fell outside them. At full rank the same test keeps all of the top 40 91% of the time, so the test is sound. SmolLM2's head is not close to low rank.
- So the head is read whole from the card every token (15.9 MB, about 8.4 s), and a token is about 61.7 MB, about 32 s.

Better 4-bit rounding, same board format (`tools/rounding.py`, `tools/rounding_check.py`; same 4 x 512 test tokens, calibration on 4 x 512 other tokens of the same file):

| Rounded part | plain | clip search | clip search weighted by input size |
|---|---|---|---|
| attention | 2.993 | 3.021 | 2.997 |
| feed-forward | 3.123 | 3.093 | 3.046 |
| embedding | 2.946 | 2.954 | 2.954 |
| head | 3.072 | 3.060 | 3.000 |
| all | 3.333 | 3.329 | 3.166 |

- Weighted everywhere is best (3.166; mixing in plain for attention and the embedding gave 3.182). With the board's int8 cache and inputs it was 3.185 for that mix, so those still cost under 0.01.
- 4-bit now costs 0.23 nats against float (2.941), down from 0.39.

GPTQ, same format (`rounding.gptq`, `tools/gptq_check.py`; calibration 16 x 512 tokens from token 4,096 on, run through the float model; same test tokens):

| Rounded part | weighted clip | GPTQ |
|---|---|---|
| attention | 3.000 | 3.051 |
| feed-forward | 3.041 | 2.999 |
| head | 2.999 | 2.963 |
| all | 3.158 | 3.165 |
| weighted attention, GPTQ feed-forward and head | | 3.096 |

- Best is the mix: weighted clipping for attention, GPTQ for the feed-forward and the head, unweighted clipping for the embedding. 3.096, and 3.103 with the board's int8 cache and inputs: 0.16 nats against float, down from 0.39 with plain rounding.
- Calibration and test text come from different parts of the same WikiText slice.

## Export and host check (Mac, 20 December 2026)

`tools/export.py` writes `artifacts/board/` in 22 s:

| File | Where on the board | Size |
|---|---|---|
| `core.bin` | flash, memory-mapped: header, norms, tokeniser (0.99 MB), attention for layers 0-26 | 14.64 of 15.07 MB |
| `sd/attn.bin` | card, read into PSRAM once at start: attention for layers 27-29 | 1.50 MB |
| `sd/experts.bin` | card, every token: 30 feed-forward blocks | 44.85 MB |
| `sd/head.bin` | card, every token: the head in 48 chunks of 1,024 rows | 15.93 MB |
| `sd/embed.bin` | card, one 512-byte row a token | 25.17 MB |

So 60.8 MB is read a token: about 32 s at 1.9 MB/s.

Runtime changes, in `runtime/` (copied from esp32-ai): up to 32 layers; width a multiple of 32 for 4-bit models; attention outside the file (`moe_set_attn`); the head read in chunks through `get_head`; the tokeniser's flag 2 (split text as SmolLM2's Digits and ByteLevel pre-tokenisers do before merging).

`runtime/host_verify/moe_verify.c` passes, in float and with the board's int8 vector arithmetic (`-DMOE_VERIFY_S3 -DMOE_S3_MAX_COLS=2048`):

- Tokeniser: 16 of 16 strings give Hugging Face's ids, 2,000 characters of WikiText among them. ASCII only.
- Forward pass, 48 positions: loss on the golden text 4.2430 against PyTorch's 4.2458 in float, 4.2549 against 4.2598 with int8 arithmetic.
- Logits differ by up to 0.32 (float) and 1.30 (int8). That is the int8 attention cache tipping on tiny differences, not a fault: PyTorch alone, float32 against float64 with the same rounding, differs by 0.30 and 1.39, and its loss by 0.003. TinyMoE's 0.05 limit doesn't apply; the pass rules are now the loss within 0.02, the logits within 0.5 (float) or 2 (int8), and in float the top token the same wherever the golden logits are not tied.
- Greedy text from "The best way to learn a new language is": "to start with a beginner's course." (then repeats).

## Step 2: one block on the board (20 December 2026)

`firmware/src/main.cpp`, made-up weights in the real layout, Arduino SD at 25 MHz, POSIX `read()` 64 KB at a time into PSRAM, `moe_s3_matvec4` on one core:

| | Measured |
|---|---|
| read one feed-forward block (1.493 MB) | 0.851 s and 0.854 s: 1.75 MB/s |
| run it | 89.4 ms |
| one layer's attention | 29.7 ms |
| one 1,024-row head chunk | 19.5 ms |

A token, worked out from these: the card 34.7 s (60.8 MB at 1.75 MB/s), the maths 4.5 s on one core (30 blocks, 30 attention layers, 48 head chunks; attention over the cache not counted). The maths is an eighth of the card time, so with the reader on the other core a token is the card time, about 35 s. Every MB less read saves about 0.57 s; the maths needs no work.

## Step 3: the whole model on the board (20 December 2026)

`firmware/src/main.cpp`. A token always needs the same weights in the same order, so a reader task on core 0 streams block 0 to 29, then head chunks 0 to 47, into two 1.5 MB PSRAM buffers while core 1 runs the maths on the one already read. The step 2 test is kept in `firmware/benchmarks/block_test.cpp`.

Getting it on the board: `pio run -t upload_model` writes core.bin in 104 s; `tools/sd_upload.py` copies the 87.5 MB of card files over USB at 0.21 MB/s, about 7 minutes.

"Once upon a time", 8 tokens, greedy:

| | Board | Mac (host check, same int8 arithmetic) |
|---|---|---|
| text | ", there was a wise old owl named" | the same |
| token ids | 28 665 436 253 9357 1573 23142 3365 | the same |
| top logit, first token | 18.83 | 18.76 |
| prompt (4 tokens, no head) | 26.3 s a token, 22 s of it waiting on the card | |
| each generated token | 35.5 s, 30.1 s of it waiting on the card | |

So a generated token takes 35.5 s, as step 2 predicted: 60.8 MB at 1.71 MB/s. Core 1 spends 5.4 s on maths and 30.1 s waiting.

Two faults found on the way: the reader starved core 0's idle task until the watchdog reset the board (fixed as TinyMoE does, with a 1 ms yield after each 64 KB read); and after that reset the card did not mount (setup now tries 3 times; after the flash it mounted first time).

## A 16K vocabulary (Mac, 20 December 2026)

`tools/vocab_cut.py`: keep the first 16,384 tokens, and only the merges whose parts and result are among them (16,132 of 48,900). 16,000 characters of WikiText, float model:

| Vocabulary | Tokens | Loss, nats a character | Head | Card a token | Card a character |
|---|---|---|---|---|---|
| full 49,152 | 3,786 | 0.748 | 15.93 MB | 35.5 s | 8.41 s |
| first 16,384 | 4,239 | 0.932 | 5.31 MB | 29.3 s | 7.77 s |

A token is 17% faster, but the text takes 12% more tokens, so text comes only 8% faster, and the loss rises 25%. That is about four times what all the 4-bit rounding costs (0.16 nats a token, about 0.04 a character). Not worth it without retraining.

## Open questions

- Context length: 256 tokens costs 3.1 MB of PSRAM; 128 frees 1.5 MB, enough to keep one feed-forward block in memory (saves about 0.8 s a token).
- The SmolLM2-360M version is about 2.7 times the reading, so about a minute a token on this layout.
