"""For ab_test.py's trials: how far each stage of the distilled model is from the original on each
passage, to see whether the passages a listener picks out are outliers. Per trial: the front's
pitch error against the original's (original timing forced) and its length ratio, and the new
decoder's multi-scale mel and phase error against Kokoro's decoder on the distilled front's inputs.
With CLIPS_DIR, also writes each named trial's "distilled front + Kokoro's decoder" clip.

usage: ab_outliers.py TRIALS_JSON STUDENTS_PT FRAME_SIDE_PT DECODER_PT OUT_JSON [CLIPS_DIR TRIAL ...]
"""
import copy
import json
import os
import sys

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from loguru import logger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lstm_swap"))
sys.path.insert(0, os.path.join(HERE, "..", "batch_first"))

from kokoro import KModel  # noqa: E402
import adaln  # noqa: E402
import common  # noqa: E402
import model as vm  # noqa: E402
import seqfwd  # noqa: E402
import students as st  # noqa: E402

logger.remove()
TRIALS, STUDENTS, FRAME_SIDE, DECODER, OUT = sys.argv[1:6]
CLIPS, WANT = (sys.argv[6], {int(x) for x in sys.argv[7:]}) if len(sys.argv) > 6 else (None, set())
torch.set_num_threads(4)
original = KModel(repo_id="hexgrad/Kokoro-82M").eval()
front = copy.deepcopy(original)
st.install(front, st.load_students(original, STUDENTS))
front = adaln.make_student(front)
adaln.load_frame_side(front, torch.load(FRAME_SIDE, weights_only=True)["state"])
front = front.eval()
decoder = vm.load(original.decoder, DECODER).eval()
gen = original.decoder.generator
spectral = common.Spectral("cpu")
trials = json.load(open(TRIALS))
# the ids aren't in trials.json; find them by text
by_text = {}
for path in sys.argv[0:0]:
    pass
rows = []
with torch.inference_mode():
    for i, t in enumerate(trials):
        ids = torch.LongTensor([[0, *t["ids"], 0]])
        ref = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{t['voice']}.pt"), weights_only=True)[len(t["ids"]) - 1]
        d0, _, dur0 = seqfwd.text_half(original, ids, ref)
        F0o, _ = seqfwd.prosody(original.predictor, d0.transpose(-1, -2) @ seqfwd.alignment(dur0), ref[:, 128:])
        d, _, dur = seqfwd.text_half(front, ids, ref)
        F0f, _ = seqfwd.prosody(front.predictor, d.transpose(-1, -2) @ seqfwd.alignment(dur0), ref[:, 128:])
        voiced = F0o[0] > 10
        aln = seqfwd.alignment(dur)
        F0, N = seqfwd.prosody(front.predictor, d.transpose(-1, -2) @ aln, ref[:, 128:])
        asr = seqfwd.text_encoder(front.text_encoder, ids) @ aln
        torch.manual_seed(i)
        teacher = original.decoder(asr, F0, N, ref[:, :128]).squeeze()
        torch.manual_seed(i)
        source = gen.m_source(gen.f0_upsamp(F0[:, None]).transpose(1, 2))[0].transpose(1, 2).squeeze(1)
        out = decoder(asr, F0, N, ref[:, :128], source=source)[0, 0]
        s = spectral(out, teacher, ("msmel", "phase"))
        rows.append({"trial": i + 1, "voice": t["voice"], "text": t["text"][:60],
                     "front_f0_rmse_hz": (F0f[0] - F0o[0])[voiced].pow(2).mean().sqrt().item(),
                     "front_length_ratio": dur.sum().item() / dur0.sum().item(),
                     "median_f0_hz": F0[0][F0[0] > 10].median().item(),
                     "decoder_msmel": s["msmel"].item(), "decoder_phase": s["phase"].item()})
        if i + 1 in WANT:
            os.makedirs(CLIPS, exist_ok=True)
            sf.write(os.path.join(CLIPS, f"trial{i + 1}-front-kokoro-decoder.wav"), teacher.numpy(), 24000)
for key in ("decoder_msmel", "decoder_phase", "front_f0_rmse_hz"):
    order = sorted(rows, key=lambda r: -r[key])
    for rank, r in enumerate(order):
        r[key + "_rank"] = rank + 1
json.dump(rows, open(OUT, "w"), indent=1)
for r in rows:
    print(r["trial"], r["voice"], f"f0 {r['median_f0_hz']:.0f} | front f0 err {r['front_f0_rmse_hz']:.1f} (#{r['front_f0_rmse_hz_rank']}) len {r['front_length_ratio']:.2f} | "
          f"decoder mel {r['decoder_msmel']:.3f} (#{r['decoder_msmel_rank']}) phase {r['decoder_phase']:.3f} (#{r['decoder_phase_rank']}) | {r['text']}", flush=True)
