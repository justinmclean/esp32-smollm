# SmolLM2 on an ESP32

All of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), a 134.5 million parameter language model, running on an M5Stack CoreS3 SE. The model is far bigger than the board's memory, so the board reads 60.8 MB from the SD card for every token. It takes 35.5 seconds a token.

It's an experiment, not something to use. In the test below, the board picked the same 8 tokens as the same rounded model on a Mac.

## Measured

| | |
|---|---|
| Each new token | 35.5 s, 30.1 s of it waiting for the card |
| Each token of the prompt | 26.3 s |
| Card speed | 1.71 MB/s |
| Loss on WikiText, original weights | 2.941 |
| Loss on WikiText, rounded as on the board | 3.103 |

From "Once upon a time", the board wrote ", there was a wise old owl named".

## How it works

| Where | What | Size |
|---|---|---|
| Flash | tokeniser, norms, attention for 27 of the 30 layers | 14.6 MB |
| PSRAM | attention for the other 3 layers, read once at the start | 1.5 MB |
| SD card | the 30 feed-forward blocks, read for every token | 44.9 MB |
| SD card | the output head, read for every token | 15.9 MB |
| SD card | the input embedding, one row a token | 25.2 MB |

Every token needs the same weights in the same order. A task on one core reads them into PSRAM buffers while the other core does the maths on the ones already read.

The weights are 4-bit, with one scale for every 32. Attention uses a clipping search weighted by the size of the inputs. The feed-forward blocks and the head use [GPTQ](https://arxiv.org/abs/2210.17323), which rounds a matrix a column at a time and adjusts the columns still to come to make up for the error so far. [PLAN.md](PLAN.md) has the full notes, with what was tried and dropped.

## Why it can't be sped up much

[TinyMoE](https://dev.to/justinmclean/running-a-100m-parameter-model-on-a-50-microcontroller-off-its-sd-card-4pgh), the 100 million parameter model I ran on this board before, could be optimised because of its structure. It's a mixture of experts: each layer has 8 and uses 2 of them for a token. So the board could read only the experts it needed, keep the popular ones in memory, and guess which came next. In the end most of them could be dropped, and the rest retrained to fit in memory.

SmolLM2 is a dense model, with far fewer options. Every token needs every weight, so there's nothing to skip or guess, and keeping a block in memory only saves reading that block. What's left is fewer bits a weight, or a smaller model. Without retraining, 3-bit feed-forward weights, a cheaper output head and a smaller vocabulary all cost too much quality.

## Run it

You need an M5Stack CoreS3 or CoreS3 SE, a microSD card with 90 MB free, [PlatformIO](https://platformio.org), and Python 3 with `torch`, `numpy`, `tokenizers` and `pyserial`.

Uploading replaces whatever is on the board, including its partition table.

1. Download the model and the calibration text, about 270 MB:

   ```bash
   mkdir -p artifacts/hf-raw
   for f in config.json tokenizer.json model.safetensors; do
     curl -L -o artifacts/hf-raw/$f https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/$f
   done
   python3 -I tools/get_wiki.py artifacts/wiki.txt
   ```

2. Convert and round it. This writes `artifacts/board`:

   ```bash
   python3 -I tools/convert.py artifacts/hf-raw artifacts/hf
   python3 -I tools/export.py artifacts
   ```

3. Put the app and the flash part of the model on the board:

   ```bash
   cd firmware
   pio run -t upload
   pio run -t upload_model
   cd ..
   ```

4. Copy the card files over USB, about 7 minutes, with the card in the board:

   ```bash
   python3 -I tools/sd_upload.py
   ```

   Or copy the four files in `artifacts/board/sd` to `/models/smollm` on the card yourself.

5. Open the serial monitor with `pio device monitor` and type a prompt.

## Serial

USB at 115200 baud.

| Type | Effect |
|---|---|
| a prompt | writes 8 tokens, always picking the most likely one |
| `gen 40 a prompt` | writes 40 tokens |

Prompts are plain ASCII. The prompt and the text together can be up to 256 tokens. Touch the screen as a token finishes to stop there.

## Check it without a board

This runs the same C code on your computer and compares it with PyTorch, once in floating point and once with the board's 8-bit arithmetic:

```bash
cc -O2 -o moe_verify runtime/host_verify/moe_verify.c -lm
./moe_verify artifacts/board
cc -O2 -DMOE_VERIFY_S3 -DMOE_S3_MAX_COLS=2048 -o moe_verify_s3 runtime/host_verify/moe_verify.c -lm
./moe_verify_s3 artifacts/board
```

Both should end with `PASSED`.

## Files

| Path | What it is |
|---|---|
| `firmware/src/main.cpp` | The app: reading the card, generating, the screen and serial |
| `firmware/benchmarks/block_test.cpp` | Times reading and running one block |
| `runtime/` | The C code that runs the model, and its vector kernels |
| `runtime/host_verify/` | The check against PyTorch |
| `tools/convert.py`, `tools/export.py` | Make the board's files from the Hugging Face model |
| `tools/get_wiki.py` | Fetches the text used for calibration and testing |
| `tools/sd_upload.py` | Copies the card files over USB |
| `tools/quality.py`, `rounding_check.py`, `gptq_check.py`, `vocab_cut.py` | The measurements in PLAN.md |
| `tools/check_reference.py` | Checks the PyTorch model against Hugging Face's own code |

## Licences

- **This project's code** is MIT ([LICENSE](LICENSE)).
- **The runtime** and some of the tools come from [esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of [slvDev's esp32-ai](https://github.com/slvDev/esp32-ai), also MIT ([LICENSE-esp32-ai](LICENSE-esp32-ai)).
- **SmolLM2** is Apache 2.0, by Hugging Face. Its weights aren't in this repository.
- **WikiText** is CC BY-SA 3.0. It isn't in this repository either.
