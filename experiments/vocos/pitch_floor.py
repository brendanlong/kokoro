"""Is the original Kokoro's rough sound on some phrase-final words its pitch curve dipping far below
the voice's range? The original model's sentences as they are, and with the predicted pitch held
at or above a share of the sentence's median pitch wherever the predictor calls the frame voiced.
A listening test of a cause, not a fix.

usage: pitch_floor.py OUT_DIR SHARE ...   (e.g. 0.6 0.8)
"""
import json
import os
import sys

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lstm_swap"))
from kokoro import KModel, KPipeline  # noqa: E402
import seqfwd  # noqa: E402

logger.remove()
OUT, shares = sys.argv[1], [float(x) for x in sys.argv[2:]]
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
m = KModel(repo_id="hexgrad/Kokoro-82M").eval()
pipes = {c: KPipeline(lang_code=c, repo_id="hexgrad/Kokoro-82M", model=False) for c in "ab"}
items = []
for i, it in enumerate(json.load(open(os.path.join(HERE, "..", "lstm_swap", "listen_texts.json")))):
    ps = pipes[it["voice"][0]].g2p(it["text"])[0]
    ids = torch.LongTensor([[0, *[m.vocab[p] for p in ps if p in m.vocab], 0]])
    ref = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{it['voice']}.pt"), weights_only=True)[len(ps) - 1]
    files = {}
    with torch.inference_mode():
        d, _, dur = seqfwd.text_half(m, ids, ref)
        aln = seqfwd.alignment(dur)
        F0, N = seqfwd.prosody(m.predictor, d.transpose(-1, -2) @ aln, ref[:, 128:])
        asr = seqfwd.text_encoder(m.text_encoder, ids) @ aln
        voiced = F0 > 10
        median = F0[voiced].median()
        for name, share in [("original", 0.0), *[(f"floor{int(100 * s)}", s) for s in shares]]:
            f0 = torch.where(voiced, F0.clamp(min=share * median), F0)
            torch.manual_seed(0)
            audio = m.decoder(asr, f0, N, ref[:, :128]).squeeze().numpy()
            files[name] = f"{i:02d}-{name}.wav"
            sf.write(os.path.join(OUT, files[name]), audio, 24000)
    low = (voiced & (F0 < 0.6 * median)).float().sum() / voiced.float().sum()
    items.append({**it, "files": files})
    print(i, it["voice"], f"median {median:.0f} Hz; voiced frames under 60% of it: {low:.0%}", flush=True)
json.dump(items, open(os.path.join(OUT, "samples.json"), "w"), indent=1, ensure_ascii=False)
