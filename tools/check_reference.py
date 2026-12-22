"""Check that tools/mixtral.py, on the converted weights, gives the logits Hugging Face's own
Llama code gives for SmolLM2. Needs transformers, which the rest of the tools don't:

    python3 -I tools/check_reference.py artifacts [path to a folder with transformers in it]

The optional folder is put at the end of sys.path, after the venv's own packages.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) > 2:
    sys.path.append(sys.argv[2])
from transformers import AutoModelForCausalLM  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from mixtral import Model, clean_wikitext  # noqa: E402

torch.set_grad_enabled(False)
art = sys.argv[1]
tok = Tokenizer.from_file(f"{art}/hf/tokenizer.json")
ids = tok.encode(clean_wikitext(open(f"{art}/wiki.txt").read())[:4000]).ids[:256]

ref = AutoModelForCausalLM.from_pretrained(f"{art}/hf-raw", dtype=torch.float32)
want = ref(torch.tensor([ids])).logits[0]

m = Model(f"{art}/hf")
m.kv8 = False
got = m.forward(ids)

err = (got - want).abs().max().item()
same = (got.argmax(-1) == want.argmax(-1)).float().mean().item()
print(f"{len(ids)} tokens: largest logit difference {err:.2e}, same top token {same:.1%}")
