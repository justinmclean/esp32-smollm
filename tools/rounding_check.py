"""Loss on held-out WikiText for three 4-bit roundings, part by part and all together:

    python3 -I tools/rounding_check.py artifacts

  plain     mixtral.quant: scale = largest weight / 7
  clip      rounding.quant_clip, least squared error
  weighted  rounding.quant_clip, squared error weighted by each input column's mean square
            input, measured on calibration text that does not overlap the test text

Test text: the first 4 x 512 tokens of artifacts/wiki.txt (as tools/quality.py).
Calibration: 4 x 512 tokens starting at token 20,000. Float weights, float cache and inputs,
so only the weight rounding differs.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402
from mixtral import Model, quant, dequant  # noqa: E402
from rounding import quant_clip  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from mixtral import clean_wikitext  # noqa: E402

CALIB_START, N, LEN = 20000, 4, 512


class Recorder(Model):
    """Adds up the square of every matrix input, per input column, keyed by the matrix."""
    def mv(self, a, w):
        key = w.data_ptr()
        sq = a.reshape(-1, a.shape[-1]).pow(2).sum(0)
        n = a.reshape(-1, a.shape[-1]).shape[0]
        s, c = self.acc.get(key, (0, 0))
        self.acc[key] = (s + sq, c + n)
        return super().mv(a, w)


def importance(base, art):
    tok = Tokenizer.from_file(f"{art}/hf/tokenizer.json")
    ids = tok.encode(clean_wikitext(open(f"{art}/wiki.txt").read())).ids
    assert len(ids) >= CALIB_START + N * LEN, len(ids)
    r = Recorder.__new__(Recorder)
    r.__dict__.update(base.__dict__)
    r.acc = {}
    for i in range(N):
        s0 = CALIB_START + i * LEN
        r.forward(ids[s0:s0 + LEN])
    by_ptr = {v.data_ptr(): k for k, v in base.W.items()}
    return {by_ptr[p]: s / c for p, (s, c) in r.acc.items()}


def rounded(base, pick, how, imp):
    m = Model.__new__(Model)
    m.__dict__.update(base.__dict__)
    W = {}
    for k, v in base.W.items():
        if v.dim() != 2 or k.endswith("gate.weight") or not pick(k):
            W[k] = v
        elif how == "plain":
            W[k] = dequant(*quant(v))
        elif how == "clip":
            W[k] = dequant(*quant_clip(v))
        else:
            W[k] = dequant(*quant_clip(v, imp.get(k)))    # the embedding has no input: plain error
    m.W = W
    return m


def main(art):
    wins = quality.windows(art, N, LEN)
    base = Model(f"{art}/hf")
    base.kv8 = False
    imp = importance(base, art)
    print(f"float {quality.loss(base, wins):.4f}")
    parts = {"attention": lambda k: "self_attn" in k, "ffn": lambda k: ".experts." in k,
             "embedding": lambda k: k == "model.embed_tokens.weight", "head": lambda k: k == "lm_head.weight",
             "all": lambda k: True}
    for name, pick in parts.items():
        row = [f"{quality.loss(rounded(base, pick, how, imp), wins):.4f}" for how in ("plain", "clip", "weighted")]
        print(f"{name:10s} plain {row[0]}  clip {row[1]}  weighted {row[2]}")


if __name__ == "__main__":
    main(sys.argv[1])
