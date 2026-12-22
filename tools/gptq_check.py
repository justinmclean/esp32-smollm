"""Loss on held-out WikiText for weighted clipping (rounding.quant_clip) against GPTQ
(rounding.gptq), both in the board's 4-bit format:

    python3 -I tools/gptq_check.py artifacts [--calib 16]

Test text: the first 4 x 512 tokens of artifacts/wiki.txt, as tools/quality.py.
Calibration: --calib windows of 512 tokens from token 4,096 on, run through the float model;
each matrix gets H, the sum of x x^T over its inputs (GPTQ), and its diagonal over the count
(the weights for quant_clip). The embedding has no input, so it gets quant_clip unweighted in
both. Float attention cache and inputs, so only the weight rounding differs.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402
from mixtral import Model, dequant, clean_wikitext  # noqa: E402
from rounding import quant_clip, gptq  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

CALIB_START, LEN = 4096, 512


class Recorder(Model):
    """Adds up x x^T over every input to each matrix, keyed by the matrix."""
    def mv(self, a, w):
        x = a.reshape(-1, a.shape[-1])
        H, n = self.acc.get(w.data_ptr(), (0, 0))
        self.acc[w.data_ptr()] = (H + x.T @ x, n + x.shape[0])
        return super().mv(a, w)


def hessians(base, art, n_win):
    tok = Tokenizer.from_file(f"{art}/hf/tokenizer.json")
    ids = tok.encode(clean_wikitext(open(f"{art}/wiki.txt").read())).ids
    assert len(ids) >= CALIB_START + n_win * LEN, len(ids)
    r = Recorder.__new__(Recorder)
    r.__dict__.update(base.__dict__)
    r.acc = {}
    for i in range(n_win):
        s0 = CALIB_START + i * LEN
        r.forward(ids[s0:s0 + LEN])
    by_ptr = {v.data_ptr(): k for k, v in base.W.items()}
    return {by_ptr[p]: (H, n) for p, (H, n) in r.acc.items()}


def rounded(base, pick, how, Hs):
    m = Model.__new__(Model)
    m.__dict__.update(base.__dict__)
    W = {}
    for k, v in base.W.items():
        if v.dim() != 2 or k.endswith("gate.weight") or not pick(k):
            W[k] = v
        elif k not in Hs:
            W[k] = dequant(*quant_clip(v))
        elif how == "weighted":
            H, n = Hs[k]
            W[k] = dequant(*quant_clip(v, torch.diag(H) / n))
        else:
            W[k] = dequant(*gptq(v, Hs[k][0]))
    m.W = W
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--calib", type=int, default=16)
    a = ap.parse_args()
    wins = quality.windows(a.art, 4, LEN)
    base = Model(f"{a.art}/hf")
    base.kv8 = False
    t0 = time.time()
    Hs = hessians(base, a.art, a.calib)
    print(f"float {quality.loss(base, wins):.4f}  ({a.calib} x {LEN} calibration tokens, {time.time() - t0:.0f} s)")
    parts = {"attention": lambda k: "self_attn" in k, "ffn": lambda k: ".experts." in k,
             "head": lambda k: k == "lm_head.weight", "all": lambda k: True}
    for name, pick in parts.items():
        out = []
        for how in ("weighted", "gptq"):
            t0 = time.time()
            m = rounded(base, pick, how, Hs)
            out.append(f"{how} {quality.loss(m, wins):.4f} ({time.time() - t0:.0f} s)")
        print(f"{name:10s} " + "  ".join(out), flush=True)


if __name__ == "__main__":
    main()
