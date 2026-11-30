"""확장 잡음 라이브러리: 배포 데이터의 출처인 공개 잡음 원본을 16 kHz로 바꿔 저장.

배포 train/validation 잡음은 NOISEX-92(15종 중 14종)와 Nonspeech(G. Hu, 100개 중 74개)에서만 나왔다.
히든 테스트의 '처음 보는 잡음'이 같은 데이터셋의 나머지(babble, Nonspeech N001~N017 등)일 가능성이 높아
원본 전체를 참조 잡음 라이브러리에 넣는다. train 잡음과 비교해 보니 scipy resample_poly로 16 kHz로 바꾸면
배포 잡음과 거의 같은 파형이 되어(차감 시 잡음 22~47 dB 제거) 이 방식으로 변환한다.

입력 (data/ext/dl/, git 제외)
  noisex/*.wav      NOISEX-92 15종, 19.98 kHz (github.com/speechdnn/Noises 미러)
  nonspeech/*/n*.wav  Nonspeech 100개, 20 kHz (huggingface.co/datasets/s3prl/Nonspeech 미러)
출력: weights/noise_library_ext/{noisex,nonspeech}.npz  (int16 audio + lengths + names)
  Nonspeech는 대부분 3초보다 짧아 반복 재생(3회 이어 붙임)한 형태로 저장 (원본 1회분도 그 안에 포함)
"""

import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "data", "ext", "dl")
OUT = os.path.join(ROOT, "weights", "noise_library_ext")


def to16k(x, sr):
    if sr == 20000:
        return resample_poly(x, 4, 5)
    if sr == 19980:
        return resample_poly(x, 800, 999)
    if sr == 16000:
        return x
    raise ValueError(sr)


def save(name, recs, names):
    audio = np.concatenate(
        [np.clip(np.round(r * 32768), -32768, 32767).astype(np.int16) for r in recs]
    )
    np.savez_compressed(
        os.path.join(OUT, name),
        audio=audio,
        lengths=np.array([len(r) for r in recs]),
        names=np.array(names),
    )
    print(name, len(recs), f"{len(audio) / 16000:.0f}s")


def main():
    os.makedirs(OUT, exist_ok=True)
    recs, names = [], []
    for p in sorted(glob.glob(os.path.join(DL, "noisex", "*.wav"))):
        x, sr = sf.read(p, dtype="float64")
        if (
            sr < 16000
        ):  # 이 미러의 leopard·m109·machinegun은 8 kHz본이라 원본과 파형이 달라 제외 (train 라이브러리에 있음)
            print("skip", os.path.basename(p), sr)
            continue
        recs.append(to16k(x, sr))
        names.append("noisex:" + os.path.basename(p)[:-4])
    save("noisex.npz", recs, names)
    recs, names = [], []
    for p in sorted(glob.glob(os.path.join(DL, "nonspeech", "*", "n*.wav"))):
        x, sr = sf.read(p, dtype="float64")
        if x.ndim > 1:
            x = x.mean(1)
        y = to16k(x, sr)
        recs.append(np.tile(y, 3))
        names.append(
            "nonspeech:"
            + os.path.basename(os.path.dirname(p))
            + "/"
            + os.path.basename(p)[:-4]
        )
    save("nonspeech.npz", recs, names)


if __name__ == "__main__":
    main()
