"""'처음 보는 잡음' 검증셋: validation clean 164개 + heldout 외부 잡음 (학습에 미사용).

히든 테스트에는 train/validation에 없는 잡음이 포함되므로, 배포 validation(잡음 종류가 train과 겹침)과
별도로 일반화 성능을 보기 위한 세트. SNR은 배포 데이터 분포(0/5/10/15 dB)를 따른다.
출력: data/ext/val_unseen/{noisy,clean}/*.wav + samples.csv  (scripts/evaluate.py --data data/ext --split val_unseen)
"""

import csv
import glob
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def main(seed=123):
    rng = np.random.default_rng(seed)
    out = os.path.join(DATA, "ext", "val_unseen")
    os.makedirs(os.path.join(out, "noisy"), exist_ok=True)
    os.makedirs(os.path.join(out, "clean"), exist_ok=True)
    with open(
        os.path.join(DATA, "validation", "samples.csv"), encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))
    noises = sorted(
        glob.glob(os.path.join(DATA, "ext", "noise", "heldout", "*.wav"))
    )
    groups = {}
    for p in noises:
        groups.setdefault(os.path.basename(p).split("_")[0], []).append(p)
    kinds = sorted(groups)
    snrs = [0.0, 5.0, 5.0, 10.0, 10.0, 10.0, 15.0, 15.0, 15.0]
    res = []
    for i, r in enumerate(rows):
        c, sr = sf.read(os.path.join(DATA, r["clean_path"]), dtype="float32")
        kind = kinds[i % len(kinds)]
        p = groups[kind][rng.integers(len(groups[kind]))]
        n, _ = sf.read(p, dtype="float32")
        if len(n) < len(c):
            n = np.tile(n, int(np.ceil(len(c) / len(n))))
        s = rng.integers(0, len(n) - len(c) + 1)
        n = n[s : s + len(c)]
        snr = snrs[rng.integers(len(snrs))]
        n = n * np.sqrt(
            (np.mean(c**2) + 1e-10) / ((np.mean(n**2) + 1e-10) * 10 ** (snr / 10))
        )
        x = c + n
        peak = np.max(np.abs(x))
        if peak > 0.99:
            x, c = x / peak * 0.99, c / peak * 0.99
        sid = r["﻿segment_id"] if "﻿segment_id" in r else r["segment_id"]
        sf.write(
            os.path.join(out, "noisy", sid + "_noisy.wav"), x, sr, subtype="PCM_16"
        )
        sf.write(os.path.join(out, "clean", sid + ".wav"), c, sr, subtype="PCM_16")
        cat = os.path.basename(p).split("_")[1] if kind == "esc" else kind
        res.append(
            {
                "segment_id": sid,
                "clean_path": f"val_unseen/clean/{sid}.wav",
                "noisy_path": f"val_unseen/noisy/{sid}_noisy.wav",
                "noise_category": kind,
                "noise_detail": cat,
                "noise_source": os.path.basename(p),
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
