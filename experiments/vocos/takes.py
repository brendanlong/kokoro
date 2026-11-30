"""Do Kokoro's own takes differ where it is least steady? The same sentences rendered by Kokoro's
decoder (behind the distilled front, so timing and pitch are fixed) with several noise seeds:
how far two takes are from each other at phrase ends and elsewhere, and how periodic (CREPE) each
take is at phrase ends. If takes differ there and some are cleaner, training on the cleanest take
could teach a student more than the average take does.

usage: takes.py TEXT_JSONL STUDENTS_PT FRAME_SIDE_PT OUT_JSON [N_SENTENCES] [SEEDS] [DECODER_PT]
With DECODER_PT, a Vocos-style decoder renders seed 0's inputs too, and its periodicity is reported
next to Kokoro's: more periodic than the teacher at phrase ends would be a voice too regular there.
"""
import itertools
import json
import os
import random
import sys

import torch
import torchcrepe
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
N = int(sys.argv[5]) if len(sys.argv) > 5 else 12
SEEDS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
DECODER = sys.argv[7] if len(sys.argv) > 7 else None
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
rng = random.Random(0)
kokoro = KModel(repo_id="hexgrad/Kokoro-82M").eval()
front = kokoro  # "-" for STUDENTS_PT or FRAME_SIDE_PT keeps the original Kokoro's, as in make_corpus.py
if STUDENTS != "-":
    st.install(kokoro, st.load_students(kokoro, STUDENTS))
if FRAME_SIDE != "-":
    front = adaln.make_student(kokoro)
    adaln.load_frame_side(front, torch.load(FRAME_SIDE, weights_only=True)["state"])
kokoro, front = kokoro.to(dev).eval(), front.to(dev).eval()
student = None
if DECODER:
    sys.path.insert(0, HERE)
    import model as vm

    student = vm.load(kokoro.decoder, DECODER).to(dev).eval()
gen = kokoro.decoder.generator
names = sorted(f[7:-3] for f in list_repo_files("hexgrad/Kokoro-82M") if f.startswith("voices/"))
lines = [json.loads(line) for line in open(TEXT)][:N]
window = torch.hann_window(1200, device=dev)
low = torch.arange(601, device=dev) * 20.0 < 2000
rows = []
with torch.inference_mode():
    for line in lines:
        voice = rng.choice([v for v in names if v[0] == line["lang"]])
        ids = torch.LongTensor([[0, *line["ids"], 0]]).to(dev)
        ref = torch.load(hf_hub_download("hexgrad/Kokoro-82M", f"voices/{voice}.pt"), weights_only=True)[len(line["ids"]) - 1].to(dev)
        d, _, dur = seqfwd.text_half(front, ids, ref)
        aln = seqfwd.alignment(dur)
        F0, N_ = seqfwd.prosody(front.predictor, d.transpose(-1, -2) @ aln, ref[:, 128:])
        asr = seqfwd.text_encoder(front.text_encoder, ids) @ aln
        f0 = F0[0]
        voiced = f0 > 10
        ending = torch.zeros_like(voiced)
        run = 0
        for j in range(len(voiced) - 1, -1, -1):  # voiced frames in the 300 ms before 150 ms without voice
            run = 0 if voiced[j] else run + 1
            if run == 12:
                ending[max(0, j - 24) : j] = True
        ending &= voiced
        takes, mags, periodicity = [], [], []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            audio = kokoro.decoder(asr, F0, N_, ref[:, :128]).squeeze()
            takes.append(audio)
            mags.append(torch.stft(audio, 1200, 300, window=window, return_complex=True)[:, :-1].abs().clamp(min=1e-5).log())
            _, p = torchcrepe.predict(audio[None], 24000, 300, 50.0, 800.0, model="full", decoder=torchcrepe.decode.viterbi,
                                      return_periodicity=True, batch_size=256, device=dev)
            periodicity.append(p[0, : len(voiced)])
        between = torch.stack([(a[low] - b[low]).abs().mean(0) for a, b in itertools.combinations(mags, 2)]).mean(0)
        per = torch.stack(periodicity)  # [seeds, frames]
        if ending.sum() < 8:
            continue
        end_per = per[:, ending].mean(1)
        extra = {}
        if student is not None:
            torch.manual_seed(0)
            source = gen.m_source(gen.f0_upsamp(F0[:, None]).transpose(1, 2))[0].transpose(1, 2).squeeze(1)
            out = student(asr, F0, N_, ref[:, :128], source=source)[0, 0]
            _, p = torchcrepe.predict(out[None], 24000, 300, 50.0, 800.0, model="full", decoder=torchcrepe.decode.viterbi,
                                      return_periodicity=True, batch_size=256, device=dev)
            p = p[0, : len(voiced)]
            extra = {"student_periodicity_phrase_end": p[ending].mean().item(), "teacher_periodicity_phrase_end": per[0, ending].mean().item(),
                     "student_periodicity_elsewhere": p[voiced & ~ending].mean().item(),
                     "teacher_periodicity_elsewhere": per[0, voiced & ~ending].mean().item()}
        rows.append({"voice": voice, "phrase_end_frames": int(ending.sum()), **extra,
                     "between_takes_phrase_end": between[ending].mean().item(),
                     "between_takes_elsewhere": between[voiced & ~ending].mean().item(),
                     "periodicity_phrase_end_by_take": [round(x, 3) for x in end_per.tolist()],
                     "periodicity_elsewhere": per[:, voiced & ~ending].mean().item()})
        print(json.dumps(rows[-1]), flush=True)
mean = lambda k: round(sum(r[k] for r in rows) / len(rows), 3)  # noqa: E731
spread = [max(r["periodicity_phrase_end_by_take"]) - min(r["periodicity_phrase_end_by_take"]) for r in rows]
summary = {"sentences": len(rows), "seeds": SEEDS, "between_takes_phrase_end": mean("between_takes_phrase_end"),
           "between_takes_elsewhere": mean("between_takes_elsewhere"), "periodicity_elsewhere": mean("periodicity_elsewhere"),
           "periodicity_phrase_end_mean": round(sum(sum(r["periodicity_phrase_end_by_take"]) / SEEDS for r in rows) / len(rows), 3),
           "periodicity_phrase_end_best_minus_worst_take": round(sum(spread) / len(spread), 3)}
if student is not None:
    summary.update({k: mean(k) for k in ("student_periodicity_phrase_end", "teacher_periodicity_phrase_end",
                                         "student_periodicity_elsewhere", "teacher_periodicity_elsewhere")})
print("SUMMARY", json.dumps(summary), flush=True)
json.dump({"summary": summary, "rows": rows}, open(OUT, "w"), indent=1)
