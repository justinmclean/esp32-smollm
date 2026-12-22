"""Turn SmolLM2 from Hugging Face into the layout tools/mixtral.py and tools/export.py read.

    python3 -I tools/convert.py artifacts/hf-raw artifacts/hf

SmolLM2 is a dense Llama model with no experts. TinyMoE's code was written for a mixture of
experts, so each layer's mlp.gate_proj, up_proj and down_proj are stored under the names it
reads, block_sparse_moe.experts.0.w1, w3 and w2, with a router of zeros that always picks
that block (softmax over one entry gives it weight 1). The output head is the input embedding (tie_word_embeddings), so lm_head is a
copy of it. Weights go from bfloat16 to float32, which mixtral.load_safetensors expects.
config.json gains num_local_experts and num_experts_per_tok, both 1.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np

RENAME = {"mlp.gate_proj": "block_sparse_moe.experts.0.w1",
          "mlp.up_proj": "block_sparse_moe.experts.0.w3",
          "mlp.down_proj": "block_sparse_moe.experts.0.w2"}


def read_bf16(path):
    """Every tensor of a bfloat16 safetensors file as float32 numpy arrays."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        raw = f.read()
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        a, b = v["data_offsets"]
        u16 = np.frombuffer(raw, "<u2", (b - a) // 2, a)
        out[k] = (u16.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


def write_f32(path, tensors):
    hdr, off = {}, 0
    for k, a in tensors.items():
        hdr[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for a in tensors.values():
            f.write(np.ascontiguousarray(a, "<f4").tobytes())


def main(src, dst):
    cfg = json.load(open(f"{src}/config.json"))
    assert cfg["model_type"] == "llama" and cfg["tie_word_embeddings"] and not cfg.get("rope_scaling")
    W = read_bf16(f"{src}/model.safetensors")
    out = {}
    for k, v in W.items():
        for a, b in RENAME.items():
            k = k.replace(a, b)
        out[k] = v
    for l in range(cfg["num_hidden_layers"]):
        out[f"model.layers.{l}.block_sparse_moe.gate.weight"] = np.zeros((1, cfg["hidden_size"]), np.float32)
    out["lm_head.weight"] = W["model.embed_tokens.weight"]
    os.makedirs(dst, exist_ok=True)
    write_f32(f"{dst}/model.safetensors", out)
    cfg.update(num_local_experts=1, num_experts_per_tok=1)
    json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)
    shutil.copy(f"{src}/tokenizer.json", f"{dst}/tokenizer.json")
    print(f"{len(out)} tensors to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
