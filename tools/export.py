"""Export SmolLM2-135M for the CoreS3, with most of its weights on the microSD card.
Adapted from research/tinymoe/export.py in github.com/justinmclean/esp32-ai (MIT).

    python3 -I tools/export.py artifacts

Reads artifacts/hf/ (tools/convert.py's output: SmolLM2 under the names TinyMoE's code reads)
and artifacts/wiki.txt, and writes to artifacts/board/:

  core.bin        flashed to the "model" partition and memory-mapped: the header, the norms,
                  the tokeniser, and the attention of as many layers as fit (from layer 0)
  sd/attn.bin     the attention of the other layers, one every attention stride bytes, read
                  into PSRAM at start (the app points the model's wq/wk/wv/wo at it)
  sd/experts.bin  the 30 feed-forward blocks, one every expert stride bytes, read every token
  sd/head.bin     the output head in chunks of MOE_HEAD_ROWS (1,024) rows, each a 4-bit matrix
                  of its own (codes, then scales), one every head stride bytes, read every token
  sd/embed.bin    the input embedding, one row every 512 bytes (one sector), one row a token
  golden.bin, golden_s3.bin, tok_golden.bin   for runtime/host_verify/moe_verify.c

Strides are each size rounded up to 4 KB; runtime/moe.h works them out the same way.

Rounding (tools/rounding.py, chosen in PLAN.md): every matrix 4-bit with one fp16 scale per
32 weights; attention by quant_clip weighted by each input column's mean square, the
feed-forward blocks and the head by GPTQ, the embedding by quant_clip. The calibration is 16
windows of 512 tokens of wiki.txt from token 4,096 on (tools/gptq_check.py).
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixtral import Model, dequant, pack, pack_embed, clean_wikitext, GROUP  # noqa: E402
from rounding import quant_clip, gptq  # noqa: E402
from gptq_check import hessians  # noqa: E402

PARTITION = 0xE60000           # the "model" partition in firmware/partitions.csv
HEADER = 1024
HEAD_ROWS = 1024               # MOE_HEAD_ROWS in runtime/moe.h
SD_EMBED_STRIDE = 512
CALIB_WINDOWS = 16


def align(n, a):
    return (n + a - 1) // a * a


class Blob:
    def __init__(self, start):
        self.b = bytearray(start)

    def put(self, data, a=16):
        self.b += bytes(align(len(self.b), a) - len(self.b))
        off = len(self.b)
        self.b += data
        return off


def f32(t):
    return t.numpy().astype("<f4").tobytes()


def byte_decoder():
    """GPT-2's map from the byte-level alphabet back to bytes."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokeniser(tok_json):
    """TTK1 for a byte-level BPE vocabulary, as research/cardmoe/board_export.py writes it
    (runtime/moe_tok.h reads it). SmolLM2 also splits digits one at a time before BPE."""
    t = json.load(open(tok_json))
    m = t["model"]
    pre = t["pre_tokenizer"]
    assert m["type"] == "BPE" and t["normalizer"] is None
    assert pre["type"] == "Sequence" and [p["type"] for p in pre["pretokenizers"]] == ["Digits", "ByteLevel"]
    assert not pre["pretokenizers"][1]["add_prefix_space"]
    dec = byte_decoder()
    vocab = m["vocab"]
    n = len(vocab)
    special = {a["content"] for a in t["added_tokens"]}
    pieces = [b"" if s in special else bytes(dec[c] for c in s).replace(b" ", "▁".encode()) for s, _ in
              sorted(vocab.items(), key=lambda kv: kv[1])]
    merges = []
    for rank, mg in enumerate(m["merges"]):
        a, b = mg if isinstance(mg, list) else mg.split(" ")
        merges.append(((vocab[a] << 16) | vocab[b], rank, vocab[a + b]))
    merges.sort()
    assert all(merges[i][0] < merges[i + 1][0] for i in range(len(merges) - 1))
    assert n < 65536 and len(merges) < 65536
    byte_char = {b: c for c, b in dec.items()}
    chars = sorted((0x2581 if b == 32 else b, vocab[byte_char[b]]) for b in range(128) if byte_char[b] in vocab)
    eot = vocab["<|endoftext|>"]
    offs, blob = [0], b""
    for p in pieces:
        blob += p
        offs.append(len(blob))
    o_offs = 64
    o_pieces = o_offs + 4 * (n + 1)
    o_merges = align(o_pieces + len(blob), 4)
    o_chars = o_merges + 8 * len(merges)
    # byte0 = n: no byte-fallback tokens. Flags: 1 no space put in front, 2 split as SmolLM2 does.
    out = struct.pack("<4s15I", b"TTK1", n, len(merges), len(chars), o_offs, o_pieces, o_merges, o_chars,
                      n, eot, eot, eot, 3, 0, 0, 0)
    out += struct.pack(f"<{n + 1}I", *offs) + blob
    out += bytes(o_merges - len(out))
    out += b"".join(struct.pack("<IHH", k, r, res) for k, r, res in merges)
    out += b"".join(struct.pack("<II", c, i) for c, i in chars)
    return out, eot


def round_all(model, Hs):
    """Codes and scales for every matrix, rounded as PLAN.md chose."""
    out = {}
    for k, v in model.W.items():
        if v.dim() != 2 or k.endswith("gate.weight"):
            continue
        if "self_attn" in k:
            H, n = Hs[k]
            out[k] = quant_clip(v, torch.diag(H) / n)
        elif ".experts." in k or k == "lm_head.weight":
            out[k] = gptq(v, Hs[k][0])
        else:
            out[k] = quant_clip(v)               # the embedding: no input to weight by
        print(f"  rounded {k}", end="\r", flush=True)
    print()
    return out


def main(art):
    dst = f"{art}/board"
    os.makedirs(f"{dst}/sd", exist_ok=True)
    model = Model(f"{art}/hf")
    model.kv8 = False
    W, L, D, F, V = model.W, model.L, model.D, model.F, model.V
    assert model.E == 1 and model.TOPK == 1 and V % HEAD_ROWS == 0
    tok = Tokenizer.from_file(f"{art}/hf/tokenizer.json")
    tok.no_truncation()

    Hs = hessians(model, art, CALIB_WINDOWS)
    R = round_all(model, Hs)
    mat = lambda k: pack(*R[k])

    core = Blob(HEADER)
    norms = [(core.put(f32(W[f"model.layers.{l}.input_layernorm.weight"])),
              core.put(f32(W[f"model.layers.{l}.post_attention_layernorm.weight"])),
              core.put(f32(W[f"model.layers.{l}.block_sparse_moe.gate.weight"]))) for l in range(L)]
    off_norm = core.put(f32(W["model.norm.weight"]))
    tok_blob, eot = tokeniser(f"{art}/hf/tokenizer.json")
    off_tok = core.put(tok_blob)
    names = ("q_proj", "k_proj", "v_proj", "o_proj")
    attn = [[mat(f"model.layers.{l}.self_attn.{n}.weight") for n in names] for l in range(L)]
    one_attn = sum(len(b) for b in attn[0])
    table_bytes = 16 + 28 * L
    in_flash = 0
    offs = [[0, 0, 0, 0] for _ in range(L)]
    for l in range(L):
        if align(len(core.b), 16) + one_attn + 64 + table_bytes > PARTITION:
            break
        offs[l] = [core.put(b) for b in attn[l]]
        in_flash += 1
    off_layers = core.put(b"".join(struct.pack("<7I", norms[l][0], norms[l][1], *offs[l], norms[l][2])
                                   for l in range(L)))

    ffn = [mat(f"model.layers.{l}.block_sparse_moe.experts.0.w1.weight") +
           mat(f"model.layers.{l}.block_sparse_moe.experts.0.w3.weight") +
           mat(f"model.layers.{l}.block_sparse_moe.experts.0.w2.weight") for l in range(L)]
    one = len(ffn[0])
    SD_EXPERT_STRIDE = align(one, 4096)
    hdr = struct.pack("<4s10I2f12I", b"TMOE", 4, D, L, model.H, model.KV, 1, 1, F, V, GROUP, model.THETA,
                      model.EPS, 0, off_layers, off_norm, 0, off_tok, len(tok_blob), one, SD_EXPERT_STRIDE,
                      SD_EMBED_STRIDE, eot, eot, 4)
    hdr += struct.pack("<f4I", 0.0, 0, 0, 0, 0)       # no skip share, no low-rank head
    hdr += bytes(128 - len(hdr))                      # no always-run experts, no token router
    core.b[:len(hdr)] = hdr
    assert len(core.b) <= PARTITION
    open(f"{dst}/core.bin", "wb").write(core.b)

    attn_stride = align(one_attn, 4096)
    with open(f"{dst}/sd/attn.bin", "wb") as f:
        for l in range(in_flash, L):
            b = b"".join(attn[l])
            f.write(b + bytes(attn_stride - len(b)))
    with open(f"{dst}/sd/experts.bin", "wb") as f:
        for b in ffn:
            f.write(b + bytes(SD_EXPERT_STRIDE - len(b)))
    q, s = R["lm_head.weight"]
    head_stride = None
    with open(f"{dst}/sd/head.bin", "wb") as f:
        for r0 in range(0, V, HEAD_ROWS):
            b = pack(q[r0:r0 + HEAD_ROWS], s[r0:r0 + HEAD_ROWS])
            head_stride = head_stride or align(len(b), 4096)
            f.write(b + bytes(head_stride - len(b)))
    q, s = R["model.embed_tokens.weight"]
    with open(f"{dst}/sd/embed.bin", "wb") as f:
        for r in range(V):
            b = pack_embed(q[r:r + 1], s[r:r + 1])
            assert len(b) <= SD_EMBED_STRIDE
            f.write(b + bytes(SD_EMBED_STRIDE - len(b)))

    # Golden: 48 tokens of WikiText through the model with exactly these rounded weights.
    qm = Model.__new__(Model)
    qm.__dict__.update(model.__dict__)
    qm.W = {k: (dequant(*R[k]) if k in R else v) for k, v in W.items()}
    qm.kv8 = True
    text = clean_wikitext(open(f"{art}/wiki.txt").read())
    ids = tok.encode(text, add_special_tokens=False).ids
    g_ids = [eot] + ids[5000:5047]

    def golden(path):
        t = []
        logits = qm.forward(g_ids, t)
        sel = torch.stack(t, 1).to(torch.int32)
        with open(path, "wb") as f:
            f.write(struct.pack("<3I", len(g_ids), V, 1))
            f.write(np.array(g_ids, "<i4").tobytes())
            f.write(logits.numpy().astype("<f4").tobytes())
            f.write(sel.numpy().astype("<i4").tobytes())
    golden(f"{dst}/golden.bin")
    qm.act8 = True                                    # the board's int8 matrix inputs
    golden(f"{dst}/golden_s3.bin")

    ascii_text = text[:2000].encode("ascii", "ignore").decode()
    tests = ["The best way to learn a new language is", "Hello world", "  two  spaces\nand a line",
             "3.14159 and 2026, 1,000,000", "It's we'll they've I'd", "Photosynthesis", "", "x",
             "tab\there", "trailing space ", "\n\nHello  there\n", "in 1999 and 2026", "a\n    b", "def f(x):\n    return x * 2\n", "Mr. O'Neil paid $12.50 (incl. tax).", ascii_text]
    with open(f"{dst}/tok_golden.bin", "wb") as fb:
        for s_ in tests:
            ids_s = tok.encode(s_, add_special_tokens=False).ids
            raw = s_.encode("utf-8")
            fb.write(struct.pack("<I", len(raw)) + raw + struct.pack(f"<I{len(ids_s)}i", len(ids_s), *ids_s))

    print(f"core.bin {len(core.b):,} of {PARTITION:,} bytes: attention for layers 0-{in_flash - 1}, "
          f"tokeniser {len(tok_blob):,} bytes")
    print(f"sd/attn.bin layers {in_flash}-{L - 1}, {(L - in_flash) * attn_stride:,} bytes")
    print(f"sd/experts.bin {L * SD_EXPERT_STRIDE:,} bytes, sd/head.bin {V // HEAD_ROWS * head_stride:,} bytes, "
          f"sd/embed.bin {V * SD_EMBED_STRIDE:,} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
