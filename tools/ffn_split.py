"""Could SmolLM2's feed-forward blocks be split into experts, with each token reading only some?

    python3 -I tools/ffn_split.py artifacts [--windows 4] [--len 512]

An upper bound, with no training: each token keeps the parts of each block that matter most
for it, chosen by looking at the block's real output (an oracle). A learned router can only do
worse, so if this costs too much, splitting without training is out.

  units   keep each token's top share of the 1,536 hidden units, by |h_i| x the size of w2's column
  groups  split the units into 8 groups of 192, by how they fire together on calibration text
          (balanced k-means), and keep each token's top N groups by the size of their output

Reports the loss on held-out WikiText (as tools/quality.py: the first windows x len tokens of
artifacts/wiki.txt), float weights and float attention cache, so only the split differs, and
for 25% kept, each layer's error: the size of what's left out over the size of the full output.
Calibration: 4 x 512 tokens from token 4,096 on, as tools/gptq_check.py.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402
from mixtral import Model  # noqa: E402

GROUPS, CALIB_START = 8, 4096


class Split(Model):
    """Runs each layer's block itself (E = 0 turns off mixtral's expert loop), keeping per token
    either the top `units` hidden units or the top `groups` of `group_of`, by real contribution."""
    mode, keep, group_of, record, errs = None, None, None, None, None

    def always(self, l, h):
        p = f"model.layers.{l}.block_sparse_moe.experts.0."
        w1, w3, w2 = (self.W[p + n + ".weight"] for n in ("w1", "w3", "w2"))
        g = torch.nn.functional.silu(h @ w1.T) * (h @ w3.T)                  # [T, F]
        full = g @ w2.T
        if self.record is not None:
            self.record[l].append(g)
        if self.mode is None:
            return full
        if self.mode == "units":
            c = g.abs() * w2.norm(dim=0)
            k = int(round(self.F * self.keep))
            m = torch.zeros_like(g, dtype=torch.bool).scatter_(1, c.topk(k, -1).indices, True)
        else:
            gi = self.group_of[l]                                            # [F] group of each unit
            parts = torch.stack([(g * (gi == e)) @ w2.T for e in range(GROUPS)], 1)   # [T, G, D]
            pick = parts.norm(dim=-1).topk(self.keep, -1).indices
            mg = torch.zeros(g.shape[0], GROUPS, dtype=torch.bool).scatter_(1, pick, True)
            m = mg[:, gi]
        y = (g * m) @ w2.T
        if self.errs is not None:
            self.errs[l].append(((full - y).norm(dim=-1) / full.norm(dim=-1)).mean().item())
        return y


def groups_for(acts, iters=30):
    """Balanced k-means of the units on their |activation| over the calibration tokens."""
    x = acts.abs().T                                                         # [F, tokens]
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    F, size = x.shape[0], x.shape[0] // GROUPS
    gen = torch.Generator().manual_seed(0)
    cent = x[torch.randperm(F, generator=gen)[:GROUPS]]
    for _ in range(iters):
        sim = x @ cent.T                                                     # [F, G]
        order = (sim.max(-1).values - sim.min(-1).values).argsort(descending=True)
        gi, left = torch.empty(F, dtype=torch.long), [size] * GROUPS
        for u in order.tolist():                                             # most decided first
            for e in sim[u].argsort(descending=True).tolist():
                if left[e]:
                    gi[u], left[e] = e, left[e] - 1
                    break
        cent = torch.stack([x[gi == e].mean(0) for e in range(GROUPS)])
        cent = cent / cent.norm(dim=-1, keepdim=True)
    return gi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--len", type=int, default=512)
    a = ap.parse_args()
    m = Split(f"{a.art}/hf")
    m.E, m.kv8 = 0, False
    test = quality.windows(a.art, a.windows, a.len)
    ids = quality.windows(a.art, CALIB_START // 512 + 4, 512)[CALIB_START // 512:]
    m.record = [[] for _ in range(m.L)]
    for w in ids:
        m.forward(w)
    m.group_of = [groups_for(torch.cat(r)) for r in m.record]
    m.record = None
    print(f"{len(test)} x {len(test[0])} test tokens; groups of {m.F // GROUPS} from {len(ids)} x 512 calibration tokens")

    print(f"full block        loss {quality.loss(m, test):.3f}")
    for mode, keeps in (("units", (0.5, 0.25, 0.125)), ("groups", (4, 2, 1))):
        for k in keeps:
            m.mode, m.keep = mode, k
            share = k if mode == "units" else k / GROUPS
            m.errs = [[] for _ in range(m.L)] if share == 0.25 else None
            line = f"{mode:6} {share:5.1%} kept  loss {quality.loss(m, test):.3f}"
            if m.errs:
                e = [sum(r) / len(r) for r in m.errs]
                line += "  error by layer: " + " ".join(f"{v:.2f}" for v in e)
            print(line, flush=True)


if __name__ == "__main__":
    main()
