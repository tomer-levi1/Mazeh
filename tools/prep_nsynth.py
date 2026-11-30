"""
Picks real notes from the NSynth dataset (free, CC BY 4.0, https://magenta.tensorflow.org/datasets/nsynth) and writes them as one raw file for match_notes.

  python3 prep_nsynth.py <folder_with_examples.json_and_audio/> <how_many> <out_prefix>

  writes <out_prefix>.f32       (how_many x 64000 float32, mono, 16 kHz, 4 s each)
         <out_prefix>_info.json (for each note: name, instrument family, source, pitch, velocity, qualities)
The notes are picked evenly across instrument families and shuffled, so any slice of the file is a fair sample.
"""
import sys, os, json, random
import numpy as np
from scipy.io import wavfile

folder, count, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ex = json.load(open(os.path.join(folder, "examples.json")))
by_family = {}
for name, e in ex.items():
    by_family.setdefault(e["instrument_family_str"], []).append(name)
rng = random.Random(7)
for v in by_family.values(): rng.shuffle(v)
picked = []
while len(picked) < count and any(by_family.values()):
    for fam in sorted(by_family):
        if by_family[fam] and len(picked) < count: picked.append(by_family[fam].pop())
rng.shuffle(picked)
L = 64000
buf = np.zeros((len(picked), L), dtype=np.float32); info = []
for i, name in enumerate(picked):
    sr, x = wavfile.read(os.path.join(folder, "audio", name + ".wav"))
    x = x.astype(np.float32) / 32768.0
    buf[i, :min(L, len(x))] = x[:L]
    e = ex[name]
    info.append({"note": name, "family": e["instrument_family_str"], "source": e["instrument_source_str"], "pitch": e["pitch"], "velocity": e["velocity"], "qualities": e.get("qualities_str", [])})
buf.tofile(out + ".f32"); json.dump(info, open(out + "_info.json", "w"))
print(len(picked), "notes ->", out + ".f32")
