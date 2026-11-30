"""외부 잡음 데이터 준비 (학습용, 추론에는 사용하지 않음).

입력: data/ext/dl/ 에 내려받은 원본
  - ESC-50 (github.com/karolpiczak/ESC-50 master.zip, CC BY-NC 3.0): esc50.zip (44.1 kHz -> 16 kHz)
  - WHAM! noise (HF philgzl/wham 미러, CC BY-NC 4.0): wham/*.parquet (48 kHz 스테레오 Opus -> 16 kHz 모노)
  - DEMAND (HF voice-biomarkers/DEMAND-acoustic-noise, CC BY 4.0): demand/*.parquet (16 kHz, 각 환경 ch01만 사용)
  (Zenodo DEMAND zip 경로도 지원: <ENV>_16k.zip)
출력: data/ext/noise/train/*.wav, data/ext/noise/heldout/*.wav (16 kHz mono)
  heldout = 학습에 쓰지 않는 잡음 -> '처음 보는 잡음' 검증용
    ESC-50 fold 5, WHAM 파일 하나(HELDOUT_WHAM), DEMAND parquet 하나(HELDOUT_DEMAND_PQ)
"""

import csv
import io
import os
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "data", "ext", "dl")
OUT = os.path.join(ROOT, "data", "ext", "noise")
HELDOUT_DEMAND = {"PCAFETER", "NRIVER", "TBUS"}
HELDOUT_WHAM = "train-002-000007.parquet"
HELDOUT_DEMAND_PQ = "train-00011.parquet"
# 사람 목소리 계열은 '잡음'으로 쓰면 음성까지 지우도록 학습될 수 있어 제외
ESC_EXCLUDE = {
    "crying_baby",
    "laughing",
    "coughing",
    "sneezing",
    "breathing",
    "snoring",
    "drinking_sipping",
}


def trim_silence(x, thr=1e-3, win=1600):
    if len(x) < win:
        return x
    n = len(x) // win
    e = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1))
    keep = np.repeat(e > thr, win)
    return x[: n * win][keep]


def main():
    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "heldout"), exist_ok=True)
    nd = 0
    for f in sorted(os.listdir(DL)):
        if not f.endswith("_16k.zip"):
            continue
        env = f.split("_")[0]
        split = "heldout" if env in HELDOUT_DEMAND else "train"
        try:
            with zipfile.ZipFile(os.path.join(DL, f)) as z:
                name = [n for n in z.namelist() if n.endswith("ch01.wav")][0]
                x, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
        except Exception as e:  # 다운로드 미완료 등
            print("skip", f, e)
            continue
        assert sr == 16000
        # 5분 파일을 30초 조각으로 저장
        for k in range(0, len(x) - 16000 * 5, 16000 * 30):
            sf.write(
                os.path.join(OUT, split, f"demand_{env}_{k // 16000:03d}.wav"),
                x[k : k + 16000 * 30],
                16000,
            )
        nd += 1
    print("DEMAND envs:", nd)

    esc = os.path.join(DL, "esc50.zip")
    ne = 0
    if os.path.exists(esc):
        with zipfile.ZipFile(esc) as z:
            meta = [n for n in z.namelist() if n.endswith("meta/esc50.csv")][0]
            rows = list(csv.DictReader(io.StringIO(z.read(meta).decode())))
            base = meta[: -len("meta/esc50.csv")]
            for r in rows:
                if r["category"] in ESC_EXCLUDE:
                    continue
                x, sr = sf.read(
                    io.BytesIO(z.read(base + "audio/" + r["filename"])), dtype="float32"
                )
                x = resample_poly(x, 160, 441).astype(np.float32)
                x = trim_silence(x)
                if len(x) < 16000:
                    continue
                split = "heldout" if r["fold"] == "5" else "train"
                sf.write(
                    os.path.join(OUT, split, f"esc_{r['category']}_{r['filename']}"),
                    x,
                    16000,
                )
                ne += 1
    print("ESC-50 clips:", ne)

    import glob
    import pyarrow.parquet as pq

    nw = 0
    for p in sorted(glob.glob(os.path.join(DL, "wham", "*.parquet"))):
        split = "heldout" if os.path.basename(p) == HELDOUT_WHAM else "train"
        for r in pq.read_table(p).to_pylist():
            x, sr = sf.read(io.BytesIO(r["audio"]), dtype="float32")
            x = x.mean(1) if x.ndim > 1 else x
            x = resample_poly(x, 1, 3).astype(np.float32) if sr == 48000 else x
            name = os.path.basename(r["name"]).replace(".ogg", ".wav")
            sf.write(os.path.join(OUT, split, "wham_" + name), x, 16000)
            nw += 1
    print("WHAM clips:", nw)

    ndp = 0
    for p in sorted(glob.glob(os.path.join(DL, "demand", "*.parquet"))):
        split = "heldout" if os.path.basename(p) == HELDOUT_DEMAND_PQ else "train"
        tag = os.path.basename(p).replace(".parquet", "")
        for j, r in enumerate(pq.read_table(p).to_pylist()):
            if r["file_name"] != "ch01":
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if sr == 48000:
                x = resample_poly(x, 1, 3).astype(np.float32)
            elif sr != 16000:
                continue
            for k in range(0, len(x) - 16000 * 5, 16000 * 30):
                sf.write(
                    os.path.join(
                        OUT, split, f"demandpq_{tag}_{j:02d}_{k // 16000:03d}.wav"
                    ),
                    x[k : k + 16000 * 30],
                    16000,
                )
            ndp += 1
    print("DEMAND(parquet) envs:", ndp)


if __name__ == "__main__":
    main()
