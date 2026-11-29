"""Where a decoder departs from its teacher: errors per frame, grouped by the frame's pitch and by
how close it is to the end of a phrase (the frames before a stretch of unvoiced frames of 150 ms
or more), on a teacher corpus's whole sentences.

usage: err_by_pitch.py VAL_CORPUS_DIR DECODER_PT OUT_JSON
"""
import collections
import json
import sys

import torch

import common
import model as vm

VAL, DECODER, OUT = sys.argv[1:4]
dev = "cuda" if torch.cuda.is_available() else "cpu"
val = common.Corpus(VAL, dev)
decoder = common.make_decoder(dev, DECODER).eval()
window = torch.hann_window(vm.N_FFT, device=dev)
freqs = torch.arange(vm.BINS, device=dev) * vm.SAMPLE_RATE / vm.N_FFT
PITCH = [(0, 90), (90, 120), (120, 160), (160, 220), (220, 300), (300, 1000)]
BANDS = {"0-2k": (0, 2000), "2-8k": (2000, 8000)}
END_FRAMES, PAUSE_FRAMES = 24, 12  # 300 ms before a pause of 150 ms or more, at 80 frames per second
acc = collections.defaultdict(lambda: collections.defaultdict(list))


def add(group, voice, values, mask):
    for key in (group, f"{group} | {voice}"):
        for name, v in values.items():
            acc[key][name].append(v[mask])


with torch.no_grad():
    for i in range(len(val.index)):
        asr, f0, n, audio, source, style, cycles0 = val.sentence(i)
        out = decoder(asr[None], f0[None], n[None], style[None], source=source[None], cycles0=cycles0[None])[0, 0]
        X = torch.stft(out, vm.N_FFT, vm.HOP, window=window, return_complex=True)[:, :-1]
        T = torch.stft(audio, vm.N_FFT, vm.HOP, window=window, return_complex=True)[:, :-1]
        voiced = f0 > 10
        # frames in the last END_FRAMES voiced frames before a pause
        unvoiced_run = torch.zeros_like(voiced)
        run = 0
        for j in range(len(voiced) - 1, -1, -1):
            run = 0 if voiced[j] else run + 1
            unvoiced_run[j] = run >= PAUSE_FRAMES
        ending = torch.zeros_like(voiced)
        for j in torch.nonzero(unvoiced_run[1:] & ~unvoiced_run[:-1]).flatten().tolist():
            ending[max(0, j - END_FRAMES - PAUSE_FRAMES) : j + 1] = True
        ending &= voiced
        values = {}
        unit = lambda Z: Z / (Z.abs() + 1e-3)  # noqa: E731
        for band, (lo, hi) in BANDS.items():
            b = (freqs >= lo) & (freqs < hi)
            w = T[b].abs() ** 0.3
            values[f"logmag_err_{band}"] = (X[b].abs().clamp(min=1e-5).log() - T[b].abs().clamp(min=1e-5).log()).abs().mean(0)
            values[f"phase_err_{band}"] = ((unit(X[b]) - unit(T[b])).abs() * w).sum(0) / w.sum(0).clamp(min=1e-9)
        voice = "lang " + val.index[i].get("lang", val.index[i]["voice"][0])
        for lo, hi in PITCH:
            add(f"pitch {lo}-{hi} Hz", voice, values, voiced & (f0 >= lo) & (f0 < hi))
        add("unvoiced", voice, values, ~voiced)
        add("phrase end (voiced)", voice, values, ending)
        add("elsewhere (voiced)", voice, values, voiced & ~ending)
        acc[f"pitch at phrase end | {voice}"]["f0_hz"].append(f0[ending])
        acc[f"pitch elsewhere | {voice}"]["f0_hz"].append(f0[voiced & ~ending])

summary = {}
for key in sorted(acc):
    cat = {k: torch.cat(v) for k, v in acc[key].items()}
    n = len(next(iter(cat.values())))
    if n:
        summary[key] = {"frames": n, **{k: round(v.float().mean().item(), 3) for k, v in cat.items()}}
        print(key, json.dumps(summary[key]), flush=True)
json.dump(summary, open(OUT, "w"), indent=1)
