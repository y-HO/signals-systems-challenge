"""'히든 테스트 모사' 검증셋: 배포 데이터에 없는 NOISEX-92 babble + Nonspeech 26개로 만든 세트.

배포 데이터는 NOISEX-92 15종 중 14종, Nonspeech 100개 중 74개만 썼다. 빠진 것(babble, N001~N017, N083~N085,
N087, N089~N093)이 히든 테스트의 '처음 보는 잡음'일 가능성이 높아 그 잡음으로 validation clean을 섞는다.
16 kHz 변환은 배포 데이터와 같은 파형이 되는 scipy resample_poly, 짧은 잡음은 반복 재생(배포 데이터에서 확인한 방식).
출력: data/ext/val_hidden_sim/{noisy,clean}/*.wav + samples.csv
"""

import csv
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DL = os.path.join(DATA, "ext", "dl")
MISSING_NS = list(range(1, 18)) + [83, 84, 85, 87, 89, 90, 91, 92, 93]


def to16k(x, sr):
    return resample_poly(x, 4, 5) if sr == 20000 else resample_poly(x, 800, 999)


def main(seed=7):
    rng = np.random.default_rng(seed)
    out = os.path.join(DATA, "ext", "val_hidden_sim")
    for d in ("noisy", "clean"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    noises = []
    x, sr = sf.read(os.path.join(DL, "noisex", "babble.wav"))
    noises.append(("babble", "noisex:babble", to16k(x, sr)))
    for n in MISSING_NS:
        for p in sorted(glob.glob(os.path.join(DL, "nonspeech", "*", f"n{n}.wav"))):
            x, sr = sf.read(p)
            noises.append(
                (f"N{n:03d}", os.path.basename(os.path.dirname(p)), to16k(x, sr))
            )
    with open(
        os.path.join(DATA, "validation", "samples.csv"), encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))
    res = []
    for i, r in enumerate(rows):
        c, sr = sf.read(os.path.join(DATA, r["clean_path"]))
        # babble은 1/4, 나머지는 Nonspeech에서 고르게
        code, cat, nz = (
            noises[0] if i % 4 == 0 else noises[1 + rng.integers(len(noises) - 1)]
        )
        if len(nz) < len(c):
            nz = np.tile(nz, int(np.ceil(len(c) / len(nz))) + 1)
        s = rng.integers(0, len(nz) - len(c) + 1)
        nz = nz[s : s + len(c)]
        snr = float(rng.choice([0.0, 5.0, 5.0, 10.0, 10.0, 10.0, 15.0, 15.0, 15.0]))
        nz = nz * np.sqrt(np.mean(c**2) / (np.mean(nz**2) * 10 ** (snr / 10) + 1e-12))
        x = c + nz
        pk = np.max(np.abs(x))
        if pk > 0.99:
            x, c = x / pk * 0.99, c / pk * 0.99
        sid = r["segment_id"]
        sf.write(
            os.path.join(out, "noisy", sid + "_noisy.wav"), x, sr, subtype="PCM_16"
        )
        sf.write(os.path.join(out, "clean", sid + ".wav"), c, sr, subtype="PCM_16")
        res.append(
            {
                "segment_id": sid,
                "clean_path": f"val_hidden_sim/clean/{sid}.wav",
                "noisy_path": f"val_hidden_sim/noisy/{sid}_noisy.wav",
                "noise_category": "babble" if code == "babble" else cat,
                "noise_code": code,
                "target_snr_db": snr,
            }
        )
    with open(os.path.join(out, "samples.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print("written", len(res))


if __name__ == "__main__":
    main()
