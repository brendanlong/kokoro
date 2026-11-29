"""VCTK 0.92 (CC BY 4.0; 110 English speakers in a hemi-anechoic chamber, 48 kHz) as real speech for
the critics: every mic1 recording at 24 kHz with its leading and trailing silence cut, end to end
in one array.

usage: prep_vctk.py OUT_DIR [ZIP]
Downloads the corpus's zip into OUT_DIR unless ZIP is given. Writes audio.i16 (samples) and
index.json ([{"speaker", "offset", "samples"}]).
"""
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip?sequence=2&isAllowed=y"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
zip_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "VCTK-Corpus-0.92.zip")
if not os.path.exists(zip_path):
    print("downloading", URL, flush=True)
    urllib.request.urlretrieve(URL, zip_path + ".part")
    os.replace(zip_path + ".part", zip_path)


def trimmed(x, rate, floor_db=-40.0, keep=0.1):
    """x without its leading and trailing stretch more than floor_db below its loudest 20 ms, keeping
    `keep` seconds of it each side."""
    hop = rate // 50
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    level = 10 * np.log10((frames.astype(np.float64) ** 2).mean(1) + 1e-12)
    loud = np.nonzero(level > level.max() + floor_db)[0]
    if len(loud) == 0:
        return x[:0]
    pad = int(keep * rate)
    return x[max(0, loud[0] * hop - pad) : min(len(x), (loud[-1] + 1) * hop + pad)]


index, at = [], 0
with zipfile.ZipFile(zip_path) as z, open(os.path.join(OUT, "audio.i16.tmp"), "wb") as out:
    names = sorted(n for n in z.namelist() if n.endswith("_mic1.flac"))
    for i, name in enumerate(names):
        x, rate = sf.read(io.BytesIO(z.read(name)), dtype="float32")
        assert rate == 48000 and x.ndim == 1, (name, rate, x.shape)
        x = trimmed(resample_poly(x, 1, 2), 24000)
        if len(x) < 24000:
            continue
        out.write((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
        index.append({"speaker": os.path.basename(name).split("_")[0], "offset": at, "samples": len(x)})
        at += len(x)
        if i % 5000 == 0:
            print(i, "of", len(names), round(at / 24000 / 3600, 2), "hours", flush=True)
os.replace(os.path.join(OUT, "audio.i16.tmp"), os.path.join(OUT, "audio.i16"))
with open(os.path.join(OUT, "index.json"), "w") as f:
    json.dump(index, f)
print("wrote", OUT, len(index), "recordings,", len({e["speaker"] for e in index}), "speakers,", round(at / 24000 / 3600, 2), "hours")
