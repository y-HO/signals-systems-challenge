"""제출용 추론: input/ 의 모든 WAV -> output/ 바로 아래 같은 파일명 WAV.

python denoise.py                                   # input/ -> output/
python denoise.py --input IN --output OUT --device cpu
"""

import argparse
import glob
import os
import time

import numpy as np
import soundfile as sf

from src.pipeline import Denoiser

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(ROOT, "input"))
    ap.add_argument("--output", default=os.path.join(ROOT, "output"))
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "model.pt"))
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument(
        "--no-library", action="store_true", help="참조 잡음 차감 없이 딥러닝 단독"
    )
    a = ap.parse_args()

    files = sorted(
        f for f in glob.glob(os.path.join(a.input, "*")) if f.lower().endswith(".wav")
    )
    if not files:
        raise SystemExit(f"WAV 파일이 없습니다: {a.input}")
    os.makedirs(a.output, exist_ok=True)
    den = Denoiser(a.weights, a.device, use_library=not a.no_library)
    print(
        f"device={den.device}, library={'on' if den.library is not None else 'off'}, files={len(files)}"
    )
    t = time.time()
    for i, f in enumerate(files, 1):
        info = sf.info(f)
        x, sr = sf.read(f, dtype="float64", always_2d=True)  # (샘플 수, 채널 수)
        if sr != 16000:
            print(f"경고: {os.path.basename(f)} 샘플링 주파수 {sr} Hz (16 kHz용 모델)")
        y = np.stack([den(x[:, c]) for c in range(x.shape[1])], axis=1)
        y = np.clip(y, -1.0, 1.0)
        assert y.shape == x.shape
        sf.write(
            os.path.join(a.output, os.path.basename(f)),
            y if y.shape[1] > 1 else y[:, 0],
            sr,
            subtype=info.subtype,
        )
        if i % 20 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  {time.time() - t:.0f}s", flush=True)
    print(f"완료: {len(files)}개 -> {a.output}")


if __name__ == "__main__":
    main()
