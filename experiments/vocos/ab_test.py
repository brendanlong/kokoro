"""A blind A/B listening test: the original Kokoro against a distilled model on held-out text.

usage: ab_test.py TEXT_JSONL STUDENTS_PT FRAME_SIDE_PT DECODER_PT OUT_DIR [N]

Each of N passages (English, 50 to 140 ids) is rendered by both models from the same ids, voice
and noise seed, each running on its own. Half the passages use af_heart. The distilled clip is
scaled to the original's overall level, so loudness can't give it away. Files get random names;
trials.json says which is which, and ab_page.py builds the page.
"""
import copy
import json
import os
import random
import secrets
import sys

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lstm_swap"))
sys.path.insert(0, os.path.join(HERE, "..", "batch_first"))

from kokoro import KModel  # noqa: E402
import adaln  # noqa: E402
import model as vm  # noqa: E402
import seqfwd  # noqa: E402
import students as st  # noqa: E402

logger.remove()
TEXT, STUDENTS, FRAME_SIDE, DECODER, OUT = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 40
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
rng = random.Random(0)
original = KModel(repo_id="hexgrad/Kokoro-82M").eval()
distilled = copy.deepcopy(original)
st.install(distilled, st.load_students(original, STUDENTS))
distilled = adaln.make_student(distilled)
adaln.load_frame_side(distilled, torch.load(FRAME_SIDE, weights_only=True)["state"])
distilled.decoder = vm.load(original.decoder, DECODER)
distilled = distilled.eval()

names = sorted(f[7:-3] for f in list_repo_files("hexgrad/Kokoro-82M") if f.startswith("voices/"))
lines = [r for r in map(json.loads, open(TEXT)) if r["lang"] in "ab" and 50 <= len(r["ids"]) <= 140]
rng.shuffle(lines)
trials = []
for i, line in enumerate(lines[:N]):
    voice = "af_heart" if i % 2 == 0 and line["lang"] == "a" else rng.choice([v for v in names if v[0] == line["lang"]])
    ids = torch.LongTensor([[0, *line["ids"], 0]])
    ref = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{voice}.pt"), weights_only=True)[len(line["ids"]) - 1]
    clips = {}
    with torch.inference_mode():
        for name, m in (("original", original), ("distilled", distilled)):
            torch.manual_seed(i)
            clips[name] = seqfwd.forward(m, ids, ref)["audio"].float()
    rms = lambda a: a.pow(2).mean().sqrt()  # noqa: E731
    clips["distilled"] = clips["distilled"] * (rms(clips["original"]) / rms(clips["distilled"]))
    files = {}
    for name, a in clips.items():
        assert a.abs().max() > 0.02, (name, i)
        files[name] = secrets.token_hex(6) + ".wav"
        sf.write(os.path.join(OUT, files[name]), a.clamp(-1, 1).numpy(), 24000)
    trials.append({"voice": voice, "text": line["text"], **files})
    print(i, voice, round(len(clips["original"]) / 24000, 1), "s", flush=True)
json.dump(trials, open(os.path.join(OUT, "trials.json"), "w"), indent=1, ensure_ascii=False)
