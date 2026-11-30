"""Validation 평가: 제출 파이프라인으로 noisy를 복원하고 clean 대비 PESQ-WB, SNR 계산.

python scripts/evaluate.py                          # data/validation 전체, 제출 설정 그대로
python scripts/evaluate.py --no-library                     # 딥러닝 단독
python scripts/evaluate.py --data data/ext --split val_unseen   # 처음 보는 잡음 검증셋
결과: 터미널에 잡음 종류별/전체 평균, --csv 로 파일별 결과 저장
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
from pesq import pesq

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 최상위
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")  # data/train, data/validation
EXT = os.path.join(
    DATA, "ext"
)  # 외부 잡음, 처음 보는 잡음 검증셋, 사전학습 원본 가중치


def snr_db(clean, est):
    return 10 * np.log10(
        np.sum(clean**2) / (np.sum((clean - est) ** 2) + 1e-12) + 1e-12
    )


def _score(args):
    c, y = args
    try:
        p = pesq(16000, c, y, "wb")
    except Exception:
        p = float("nan")
    return p, snr_db(c, y)


def read_rows(data, split):
    with open(os.path.join(data, split, "samples.csv"), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def evaluate_fn(fn, data, split, save=None, limit=None, verbose=False):
    """fn: 1-D numpy 파형 -> 1-D numpy 파형."""
    rows = read_rows(data, split)
    if limit:
        rows = rows[:limit]
    outs, clean = [], []
    for i, r in enumerate(rows):
        x = sf.read(os.path.join(data, r["noisy_path"]), dtype="float64")[0]
        clean.append(sf.read(os.path.join(data, r["clean_path"]), dtype="float64")[0])
        outs.append(np.asarray(fn(x), dtype=np.float64))
        r["route"] = getattr(fn, "last_route", "")
        if verbose and (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    if save:
        os.makedirs(save, exist_ok=True)
        for r, y in zip(rows, outs):
            sf.write(
                os.path.join(save, os.path.basename(r["noisy_path"])),
                y,
                16000,
                subtype="FLOAT",
            )
    with ProcessPoolExecutor(max_workers=4) as ex:
        scores = list(ex.map(_score, list(zip(clean, outs))))
    for r, (p, s) in zip(rows, scores):
        r["pesq"], r["snr"] = p, s
    return rows


def evaluate(model, device, data, split, batch=1, limit=None):
    """학습 중 검증용: 딥러닝 모델 단독."""
    from src.enhance import enhance_batch

    return evaluate_fn(
        lambda x: enhance_batch(model, [x.astype(np.float32)], device)[0],
        data,
        split,
        limit=limit,
    )


def summarize(rows, key="noise_category"):
    P = np.array([r["pesq"] for r in rows], dtype=float)
    S = np.array([r["snr"] for r in rows], dtype=float)
    out = {"pesq": float(np.nanmean(P)), "snr": float(np.mean(S))}
    for k in (key, "route"):
        groups = {}
        for r in rows:
            groups.setdefault(r.get(k, ""), []).append(r["pesq"])
        out["by_" + k] = {
            g: (len(v), float(np.nanmean(v))) for g, v in sorted(groups.items())
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "model.pt"))
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--split", default="validation")
    ap.add_argument(
        "--save", default=None, help="복원 WAV 저장 폴더 (예: output_validation)"
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument(
        "--no-library", action="store_true", help="참조 잡음 차감 없이 딥러닝 단독"
    )
    ap.add_argument(
        "--arch", default=None, help="arch 정보가 없는 원본 체크포인트 평가용"
    )
    ap.add_argument(
        "--no-ext", action="store_true", help="확장 잡음 라이브러리(공개 원본) 끄기"
    )
    a = ap.parse_args()
    from src.pipeline import Denoiser

    fn = Denoiser(
        a.weights,
        a.device,
        use_library=not a.no_library,
        arch=a.arch,
        use_ext=not a.no_ext,
    )
    t = time.time()
    rows = evaluate_fn(fn, a.data, a.split, a.save, a.limit, verbose=True)
    s = summarize(rows)
    for k, (n, p) in s["by_noise_category"].items():
        print(f"  {k:22s} n={n:3d} PESQ={p:.3f}")
    for k, (n, p) in s["by_route"].items():
        print(f"  route={k:14s} n={n:3d} PESQ={p:.3f}")
    print(
        f"[{a.split}] PESQ-WB={s['pesq']:.4f}  SNR={s['snr']:.2f} dB  ({len(rows)} files, {time.time()-t:.0f}s)"
    )
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
