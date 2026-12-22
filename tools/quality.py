"""What the board's rounding costs SmolLM2, on held-out WikiText, before anything is exported.

    python3 -I tools/quality.py artifacts [--windows 8] [--len 512]

Loss (mean negative log likelihood a token, nats) for:
  float      the converted model as Hugging Face runs it (float32)
  4-bit      every matrix 4-bit, one fp16 scale per 32 (embedding and head included), with
             the board's int8 attention cache and int8 matrix inputs
  3-bit ffn  the same with the feed-forward blocks 3-bit (TinyMoE's expert format)
Then, for each, the low-rank output head: the head's rank-R copy (as tools/export.py builds
it) picks the best `keep` tokens, and only those are scored exactly. Reported as the share
of positions where the kept tokens include all of the exact head's top 40, and the share of
the top-40 probability (temperature 0.7, as the board samples) that falls outside the kept
tokens.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mixtral  # noqa: E402
from mixtral import Model, quant, dequant, clean_wikitext  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOP_K, TEMPERATURE = 40, 0.7


def windows(art, n, length):
    tok = Tokenizer.from_file(f"{art}/hf/tokenizer.json")
    ids = tok.encode(clean_wikitext(open(f"{art}/wiki.txt").read())).ids
    assert len(ids) >= n * length, (len(ids), n * length)
    return [ids[i * length:(i + 1) * length] for i in range(n)]


def loss(m, wins):
    total, count = 0.0, 0
    for w in wins:
        logits = m.forward(w)[:-1]
        total += torch.nn.functional.cross_entropy(logits, torch.tensor(w[1:]), reduction="sum").item()
        count += len(w) - 1
    return total / count


def hidden(m, wins):
    """The final normed state at every position: the head swapped for the identity."""
    h = type(m).__new__(type(m))
    h.__dict__.update(m.__dict__)
    h.W = dict(m.W)
    h.W["lm_head.weight"] = torch.eye(m.D)
    h.act8 = False
    return torch.cat([h.forward(w) for w in wins])


def lowrank(m, wins, ranks, keeps):
    hs = hidden(m, wins)
    head = m.W["lm_head.weight"]                       # already rounded in a quantised copy
    exact = hs @ head.T
    top = exact.topk(TOP_K, -1)
    p = (top.values / TEMPERATURE).softmax(-1)
    U, S, Vt = torch.linalg.svd(dequant(*quant(head)), full_matrices=False)
    out = []
    for r in ranks:
        A = dequant(*quant(U[:, :r] * S[:r]))
        rough = (hs @ Vt[:r].T) @ A.T
        for k in keeps:
            kept = torch.zeros_like(rough, dtype=torch.bool)
            kept.scatter_(1, rough.topk(k, -1).indices, True)
            hit = kept.gather(1, top.indices)
            out.append((r, k, hit.all(-1).float().mean().item(), (p * ~hit).sum(-1).mean().item()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--len", type=int, default=512)
    a = ap.parse_args()
    wins = windows(a.art, a.windows, a.len)
    print(f"{a.windows} windows of {a.len} tokens of WikiText")

    base = Model(f"{a.art}/hf")
    base.kv8 = False
    print(f"float      loss {loss(base, wins):.4f}")
    for name, bits in (("4-bit", 4), ("3-bit ffn", 3)):
        mixtral.EXPERT_BITS = bits                     # read by Model.quantised for the experts
        m = base.quantised()
        m.kv8 = m.act8 = True
        print(f"{name:10s} loss {loss(m, wins):.4f}")
        for r, k, allin, lost in lowrank(m, wins, (64, 96, 128), (256, 512, 1024)):
            print(f"  low-rank head R {r:3d} keep {k:4d}: all top {TOP_K} kept {allin:6.1%}, "
                  f"probability outside {lost:.3%}")


if __name__ == "__main__":
    main()
