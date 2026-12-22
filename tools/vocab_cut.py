"""What cutting SmolLM2's vocabulary to its first N tokens would cost, on held-out WikiText.

    python3 -I tools/vocab_cut.py artifacts [--keep 16384] [--chunks 8] [--chars 2000]

The head then has N rows, so the board reads less a token. The tokeniser must then never
give an id of N or more: a merge is kept only if both its parts and its result are under N.
The same text then takes more tokens, and the model has to predict splits it rarely saw.

Reports, for the full and the cut vocabulary, on the same text (chunks of WikiText from
character 20,000 on, each with <|endoftext|> in front):
  tokens       how many the text takes
  nats/char    the float model's loss on it per character, so the two are comparable (the
               cut model's softmax runs over the first N logits only)
and the board's card reading a token and a character, from step 3's 1.71 MB/s.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixtral import Model, clean_wikitext  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

CARD_MB_S = 1.71                       # PLAN.md, step 3
FFN_MB = 44.851200                     # sd/experts.bin
ROW_BYTES = 576 // 2 + 576 // 16       # a 4-bit head row with its scales


def cut_tokenizer(path, keep):
    j = json.load(open(path))
    vocab = j["model"]["vocab"]
    merges = j["model"]["merges"]
    pairs = [m.split(" ") if isinstance(m, str) else m for m in merges]
    kept = [p for p in pairs if vocab[p[0]] < keep and vocab[p[1]] < keep and vocab[p[0] + p[1]] < keep]
    j["model"]["vocab"] = {k: v for k, v in vocab.items() if v < keep}
    j["model"]["merges"] = [" ".join(p) if isinstance(merges[0], str) else p for p in kept]
    j["added_tokens"] = [t for t in j["added_tokens"] if t["id"] < keep]
    return Tokenizer.from_str(json.dumps(j)), len(pairs), len(kept)


def score(m, ids, keep):
    with torch.no_grad():
        logits = m.forward([0] + ids)[:-1, :keep]
    return torch.nn.functional.cross_entropy(logits, torch.tensor(ids), reduction="sum").item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("--keep", type=int, default=16384)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--chars", type=int, default=2000)
    a = ap.parse_args()
    full = Tokenizer.from_file(f"{a.art}/hf/tokenizer.json")
    cut, n_merges, n_kept = cut_tokenizer(f"{a.art}/hf/tokenizer.json", a.keep)
    print(f"merges kept: {n_kept:,} of {n_merges:,}")
    text = clean_wikitext(open(f"{a.art}/wiki.txt").read())
    chunks = [text[20000 + i * a.chars:20000 + (i + 1) * a.chars] for i in range(a.chunks)]
    m = Model(f"{a.art}/hf")
    V = m.W["lm_head.weight"].shape[0]
    chars = sum(len(c) for c in chunks)
    rows = []
    for name, tok, keep in (("full", full, V), (f"first {a.keep:,}", cut, a.keep)):
        n = nll = 0
        for c in chunks:
            ids = tok.encode(c).ids
            assert max(ids) < keep and tok.decode(ids) == c, name
            n += len(ids)
            nll += score(m, ids, keep)
        head_mb = keep * ROW_BYTES / 1e6
        s_tok = (FFN_MB + head_mb) / CARD_MB_S
        rows.append((name, n, nll / chars, head_mb, s_tok, s_tok * n / chars))
    print(f"{chars:,} characters of WikiText, float model")
    print(f"{'vocabulary':<14}{'tokens':>8}{'nats/char':>11}{'head MB':>9}{'s/token':>9}{'s/char':>8}")
    for r in rows:
        print(f"{r[0]:<14}{r[1]:>8,}{r[2]:>11.4f}{r[3]:>9.2f}{r[4]:>9.1f}{r[5]:>8.2f}")


if __name__ == "__main__":
    main()
