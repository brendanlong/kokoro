"""Does a distilled front treat phrase ends as the original Kokoro does? Pitch, energy and voicing in
the last 300 ms before each pause (a comma, semicolon or full stop's token) and elsewhere, for the
original model, the LSTM-swap students alone, and the students with the batch-first predictor.

usage: front_phrase_ends.py TEXT_JSONL STUDENTS_PT FRAME_SIDE_PT OUT_JSON [N]
"""
import collections
import json
import os
import random
import sys

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lstm_swap"))
sys.path.insert(0, os.path.join(HERE, "..", "batch_first"))

from kokoro import KModel  # noqa: E402
import adaln  # noqa: E402
import seqfwd  # noqa: E402
import students as st  # noqa: E402

logger.remove()
TEXT, STUDENTS, FRAME_SIDE, OUT = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 60
torch.set_num_threads(4)
rng = random.Random(0)
original = KModel(repo_id="hexgrad/Kokoro-82M").eval()
lstmfree = KModel(repo_id="hexgrad/Kokoro-82M").eval()
st.install(lstmfree, st.load_students(lstmfree, STUDENTS))
front = adaln.make_student(lstmfree)
adaln.load_frame_side(front, torch.load(FRAME_SIDE, weights_only=True)["state"])
models = {"original": original, "lstm-free": lstmfree, "full front": front.eval()}
pauses = {original.vocab[p] for p in ",;.!?:—" if p in original.vocab}
names = sorted(f[7:-3] for f in list_repo_files("hexgrad/Kokoro-82M") if f.startswith("voices/"))
acc = collections.defaultdict(lambda: collections.defaultdict(list))
with torch.inference_mode():
    for line in [json.loads(x) for x in open(TEXT)][:N]:
        voice = rng.choice([v for v in names if v[0] == line["lang"]])
        ids = torch.LongTensor([[0, *line["ids"], 0]])
        ref = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{voice}.pt"), weights_only=True)[len(line["ids"]) - 1]
        for name, m in models.items():
            d, _, dur = seqfwd.text_half(m, ids, ref)
            F0, En = seqfwd.prosody(m.predictor, d.transpose(-1, -2) @ seqfwd.alignment(dur), ref[:, 128:])
            f0, en = F0[0], En[0]
            edges = torch.cat([torch.zeros(1, dtype=torch.long), dur.cumsum(0)]) * 2
            ending = torch.zeros_like(f0, dtype=torch.bool)
            for j, tok in enumerate(ids[0].tolist()):
                if tok in pauses:
                    ending[max(0, edges[j].item() - 24) : edges[j].item()] = True
            for where, mask in (("phrase end", ending), ("elsewhere", ~ending)):
                a = acc[f"{name} | {where}"]
                a["f0_hz_voiced"].append(f0[mask & (f0 > 10)])
                a["voiced_share"].append((f0[mask] > 10).float())
                a["below_80hz_share"].append((f0[mask] < 80).float())
                a["energy"].append(en[mask])
summary = {k: {m: round(torch.cat(v).float().mean().item(), 3) for m, v in a.items()} for k, a in sorted(acc.items())}
for k, v in summary.items():
    print(k, json.dumps(v), flush=True)
json.dump(summary, open(OUT, "w"), indent=1)
