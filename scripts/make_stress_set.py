"""스트레스 테스트 세트: 가진 잡음을 전부 섞어 만든 대규모 검증셋.

validation clean 164개를 두 번씩 써서 328개를 만든다. 잡음 풀(그룹)은 다음과 같다.
  public_missing  배포 데이터에 없는 공개 원본 (NOISEX babble, Nonspeech 26개)  -> 히든 가설
  public_other    NOISEX 원본의 다른 구간 + 배포에 있던 Nonspeech 원본
  ext_heldout     학습에 안 쓴 외부 잡음 (ESC-50 fold 5, WHAM! 1개, DEMAND 2개 환경)
  ext_train       파인튜닝에 쓴 외부 잡음 (ESC-50 fold 1~4, WHAM!, DEMAND)
  synthetic       인공 잡음 (새로 만든 백색/분홍/갈색 잡음, 전원 험, 처프, 충격음, 진폭 변조 잡음)
  mixture         위 풀에서 두 개를 섞은 잡음
SNR: -5 dB 10%, 나머지는 0/5/10/15 dB (배포 데이터 비율과 비슷하게).
출력: data/ext/val_stress/{noisy,clean}/*.wav + samples.csv
"""

import csv
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EXT = os.path.join(DATA, "ext")
DL = os.path.join(EXT, "dl")
SR = 16000
L = 48000
MISSING_NS = set(list(range(1, 18)) + [83, 84, 85, 87, 89, 90, 91, 92, 93])


def to16k(x, sr):
    if sr == 20000:
        return resample_poly(x, 4, 5)
    if sr == 19980:
        return resample_poly(x, 800, 999)
    return x


def load_pools():
    pools = {
        k: [] for k in ["public_missing", "public_other", "ext_heldout", "ext_train"]
    }
    for p in sorted(glob.glob(os.path.join(DL, "noisex", "*.wav"))):
        x, sr = sf.read(p)
        if sr < 16000:
            continue
        name = os.path.basename(p)[:-4]
        pools["public_missing" if name == "babble" else "public_other"].append(
            ("noisex:" + name, to16k(x, sr))
        )
    for p in sorted(glob.glob(os.path.join(DL, "nonspeech", "*", "n*.wav"))):
        x, sr = sf.read(p)
        n = int(os.path.basename(p)[1:-4])
        name = "nonspeech:" + os.path.basename(os.path.dirname(p)) + f"/n{n}"
        pools["public_missing" if n in MISSING_NS else "public_other"].append(
            (name, to16k(x, sr))
        )
    for split, key in [("heldout", "ext_heldout"), ("train", "ext_train")]:
        files = sorted(glob.glob(os.path.join(EXT, "noise", split, "*.wav")))
        rng = np.random.default_rng(1)
        for p in rng.choice(files, size=min(400, len(files)), replace=False):
            x, _ = sf.read(p)
            pools[key].append((os.path.basename(p)[:-4], x))
    return pools


def synthetic(rng):
    t = np.arange(L) / SR
    kind = rng.choice(["white", "pink", "brown", "hum", "chirp", "impulse", "am_noise"])
    w = rng.standard_normal(L)
    if kind == "white":
        x = w
    elif kind == "pink":
        x = lfilter(
            [0.049922035, -0.095993537, 0.050612699, -0.004408786],
            [1, -2.494956002, 2.017265875, -0.522189400],
            w,
        )
    elif kind == "brown":
        x = np.cumsum(w)
        x = x - np.convolve(x, np.ones(801) / 801, mode="same")
    elif kind == "hum":
        f0 = rng.choice([50.0, 60.0])
        x = sum(
            rng.uniform(0.2, 1)
            / k
            * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
            for k in range(1, 12)
        )
        x = x + 0.05 * w
    elif kind == "chirp":
        f1, f2 = rng.uniform(200, 1000), rng.uniform(2000, 7000)
        x = np.sin(2 * np.pi * (f1 * t + (f2 - f1) / (2 * t[-1]) * t**2)) + 0.05 * w
    elif kind == "impulse":
        x = np.zeros(L)
        for s in rng.integers(0, L - 400, size=rng.integers(5, 40)):
            x[s : s + 400] += rng.standard_normal(400) * np.exp(-np.arange(400) / 60)
        x = x + 0.01 * w
    else:  # am_noise
        x = w * (1 + 0.9 * np.sin(2 * np.pi * rng.uniform(0.5, 8) * t))
    return "synthetic:" + kind, x


def crop(x, rng):
    if len(x) < L:
        x = np.tile(x, int(np.ceil(L / len(x))) + 1)
    s = rng.integers(0, len(x) - L + 1)
    return x[s : s + L]


def main(seed=2024):
    rng = np.random.default_rng(seed)
    pools = load_pools()
    groups = [
        "public_missing",
        "public_other",
        "ext_heldout",
        "ext_train",
        "synthetic",
        "mixture",
    ]
    out = os.path.join(EXT, "val_stress")
    for d in ("noisy", "clean"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    with open(
        os.path.join(DATA, "validation", "samples.csv"), encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))
    res = []
    for rep in range(2):
        for i, r in enumerate(rows):
            c, _ = sf.read(os.path.join(DATA, r["clean_path"]))
            g = groups[(i + rep * 3) % len(groups)]
            if g == "synthetic":
                name, nz = synthetic(rng)
            elif g == "mixture":
                parts = []
                for _ in range(2):
                    gg = rng.choice(
                        [
                            "public_missing",
                            "public_other",
                            "ext_heldout",
                            "ext_train",
                            "synthetic",
                        ]
                    )
                    nm, x = (
                        synthetic(rng)
                        if gg == "synthetic"
                        else pools[gg][rng.integers(len(pools[gg]))]
                    )
                    x = crop(x, rng)
                    parts.append((nm, x / (np.std(x) + 1e-9)))
                name = parts[0][0] + " + " + parts[1][0]
                nz = parts[0][1] + parts[1][1] * rng.uniform(0.3, 1.0)
            else:
                name, nz = pools[g][rng.integers(len(pools[g]))]
            nz = crop(nz, rng)
            snr = (
                -5.0
                if rng.random() < 0.1
                else float(
                    rng.choice([0.0, 5.0, 5.0, 10.0, 10.0, 10.0, 15.0, 15.0, 15.0])
                )
            )
            nz = nz * np.sqrt(
                np.mean(c**2) / (np.mean(nz**2) * 10 ** (snr / 10) + 1e-12)
            )
            x = c + nz
            pk = np.max(np.abs(x))
            cc = c
            if pk > 0.99:
                x, cc = x / pk * 0.99, c / pk * 0.99
            sid = f"{r['segment_id']}_r{rep}"
            sf.write(
                os.path.join(out, "noisy", sid + "_noisy.wav"), x, SR, subtype="PCM_16"
            )
            sf.write(os.path.join(out, "clean", sid + ".wav"), cc, SR, subtype="PCM_16")
            res.append(
                {
                    "segment_id": sid,
                    "clean_path": f"val_stress/clean/{sid}.wav",
                    "noisy_path": f"val_stress/noisy/{sid}_noisy.wav",
                    "noise_category": g,
                    "noise_source": name,
                    "target_snr_db": snr,
                }
            )
    with open(os.path.join(out, "samples.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print(
        "written",
        len(res),
        {g: sum(r["noise_category"] == g for r in res) for g in groups},
    )


if __name__ == "__main__":
    main()
