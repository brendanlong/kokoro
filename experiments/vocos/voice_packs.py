"""How Kokoro's voice packs are built: is a voice's style a fixed vector plus something that depends
only on the input's length, shared by all voices?

Each pack is [510, 1, 256]: a style vector per input length; the first 128 dimensions go to the
decoder (timbre), the last 128 to the duration and pitch predictors (prosody). For each half this
fits style[voice, length] = voice vector + length vector (the two-way additive model) and
reports how much of the variance each part explains, then how many extra voice-by-length factors
(a low-rank interaction) the rest needs.

usage: voice_packs.py OUT_JSON
"""
import json
import sys

import torch
from huggingface_hub import hf_hub_download, list_repo_files

names = sorted(f[7:-3] for f in list_repo_files("hexgrad/Kokoro-82M") if f.startswith("voices/"))
packs = torch.stack([torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{n}.pt"), weights_only=True)[:, 0]
                     for n in names]).double()  # [voices, 510, 256]
summary = {"voices": len(names)}
for half, sl in (("timbre (decoder)", slice(0, 128)), ("prosody (predictors)", slice(128, 256))):
    x = packs[:, :, sl]
    grand = x.mean((0, 1), keepdim=True)
    voice = x.mean(1, keepdim=True) - grand
    length = x.mean(0, keepdim=True) - grand
    rest = x - grand - voice - length
    total = (x - grand).pow(2).sum()
    r = {"voice share": (voice.pow(2).sum() * x.shape[1] / total).item(),
         "length share": (length.pow(2).sum() * x.shape[0] / total).item(),
         "voice x length share": (rest.pow(2).sum() / total).item()}
    # how much of the interaction a few shared length curves per voice explain
    s = torch.linalg.svdvals(rest.reshape(x.shape[0], -1))  # voices x (length, dim)
    for k in (1, 2, 4, 8):
        r[f"interaction left after {k} factors"] = (s[k:].pow(2).sum() / total).item()
    # by length: how far a row is from the voice's long-input row (cosine), averaged over voices
    ref = x[:, 199]
    cos = torch.nn.functional.cosine_similarity(x, ref[:, None], dim=-1).mean(0)
    r["cosine to row 200 at length"] = {str(n): round(cos[n - 1].item(), 3) for n in (1, 5, 10, 22, 50, 100, 300, 510)}
    # are the short rows more alike across voices than the long ones?
    def across(n):
        v = x[:, n - 1]
        c = torch.nn.functional.cosine_similarity(v[:, None], v[None], dim=-1)
        return round(((c.sum() - c.diag().sum()) / (c.numel() - len(v))).item(), 3)
    r["mean cosine between voices at length"] = {str(n): across(n) for n in (1, 10, 50, 200, 510)}
    summary[half] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    print(half, json.dumps(summary[half]), flush=True)
json.dump(summary, open(sys.argv[1], "w"), indent=1)
