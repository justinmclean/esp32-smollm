"""4-bit rounding with a clipping search, in the board's existing format (codes -8..7, one
fp16 scale per 32 weights along each row, as mixtral.quant), so nothing on the board changes.

For each group of 32 the scale is the one of several clipping ratios that rounds the group
with the least error, as mixtral.quant3 does for 3-bit. The error is plain squared error, or,
given importance (one weight per input column, the mean square of that column's input on
some calibration text), squared error weighted by it: columns whose inputs are large matter
more to the output.
"""
import torch

from mixtral import GROUP

CLIPS4 = tuple(1.0 - 0.025 * i for i in range(17))      # 1.0 down to 0.6


def quant_clip(w, importance=None, clips=CLIPS4):
    r, c = w.shape
    assert c % GROUP == 0
    g = w.reshape(r, c // GROUP, GROUP)
    imp = torch.ones(c) if importance is None else importance.float()
    imp = imp.reshape(1, c // GROUP, GROUP)
    amax = g.abs().amax(-1, keepdim=True)
    best_q = best_s = err = None
    for clip in clips:
        s = (amax * clip / 7).to(torch.float16)
        s[s == 0] = 1
        sf = s.float()
        q = torch.clamp(torch.round(g / sf), -8, 7)
        e = (((q * sf - g) ** 2) * imp).sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, err = q, s, e
        else:
            take = e < err
            best_q = torch.where(take, q, best_q)
            best_s = torch.where(take, s, best_s)
            err = torch.minimum(e, err)
    return best_q.to(torch.int8).reshape(r, c), best_s[..., 0]


def gptq(w, H, blocksize=128, percdamp=0.01, clips=CLIPS4):
    """GPTQ (Frantar et al. 2022, github.com/IST-DASLab/gptq), in the same format: the input
    columns are rounded in order, and the error each leaves is spread over the columns not yet
    rounded, through the inverse of H = sum of x x^T over the calibration inputs. Each group's
    scale is chosen when its first column comes up, by quant_clip's weighted search on the
    group's weights as they are by then (weights: the diagonal of H).
    Returns codes [rows, cols] (int8) and scales [rows, cols/GROUP] (float16), as quant_clip."""
    W = w.clone().float()
    rows, cols = W.shape
    assert cols % GROUP == 0 and blocksize % GROUP == 0
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    imp = torch.diag(H)
    Q = torch.zeros(rows, cols, dtype=torch.int8)
    S = torch.zeros(rows, cols // GROUP, dtype=torch.float16)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % GROUP == 0:
                _, s = quant_clip(W1[:, i:i + GROUP], imp[col:col + GROUP], clips)
                S[:, col // GROUP] = s[:, 0]
                sf = s[:, 0].float()
            w_col = W1[:, i]
            q = torch.clamp(torch.round(w_col / sf), -8, 7)
            Q[:, col] = q.to(torch.int8)
            err = (w_col - q * sf) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, S
