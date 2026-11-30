"""제출 파이프라인: [참조 잡음 차감(선택)] -> [딥러닝 잡음 제거].

1. src/classic/reference.py 의 NoiseLibrary(= train 데이터의 noisy - clean 잡음 파형 1,296개)에서
   정합 필터(FFT 상호상관)로 입력과 같은 잡음 구간을 찾아 크기를 맞춰 뺀다.
2. 차감 전후 '잡음 바닥'(가장 조용한 10% 프레임 평균 파워)이 MATCH_DB 넘게 줄었으면
   라이브러리에 있는 잡음으로 보고 차감 결과를, 아니면 원래 입력을 딥러닝 모델에 넣는다.
   (처음 보는 잡음은 자동으로 2번 경로 = 딥러닝 단독)
3. 딥러닝 모델(MossFormerGAN-SE-16K)이 남은 잡음을 제거한다.
"""

import os

import numpy as np
import torch

from .enhance import enhance_batch, get_device, load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCH_DB = 1.0


def noise_floor(x, frame=512, hop=256):
    f = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    p = np.sort(np.mean(f**2, axis=1))
    return p[: max(1, len(p) // 10)].mean()


class Denoiser:
    def __init__(
        self, weights=None, device="auto", use_library=True, arch=None, use_ext=True
    ):
        self.device = get_device(device) if isinstance(device, str) else device
        self.model = load_model(
            weights or os.path.join(ROOT, "weights", "model.pt"), self.device, arch
        )
        self.library = None
        if use_library:
            from .classic.reference import NoiseLibrary

            self.library = NoiseLibrary(use_ext=use_ext)
        self.last_route = None

    def __call__(self, x):
        """x: 1-D float 파형 (16 kHz) -> 같은 길이의 복원 파형."""
        x = np.asarray(x, dtype=np.float64)
        inp = x
        self.last_route = "dnn"
        if self.library is not None:
            # 확장 라이브러리(공개 원본 녹음)가 있으면 '기존만' / '기존+확장' 두 가지로 차감해 보고
            # 잡음 바닥이 더 많이 줄어든 쪽을 쓴다 (깨끗한 음성 없이 판단 가능한 기준)
            options = [False, True] if self.library.long is not None else [False]
            best_drop, best_res = -np.inf, None
            for use_long in options:
                noise, _ = self.library.estimate_noise(x, use_long=use_long)
                residual = x - noise
                drop = 10 * np.log10(noise_floor(x) / max(noise_floor(residual), 1e-20))
                if drop > best_drop:
                    best_drop, best_res = drop, residual
                    self.last_route = (
                        "library+dnn" if not use_long else "library_ext+dnn"
                    )
            if best_drop > MATCH_DB:
                inp = best_res
            else:
                self.last_route = "dnn"
        y = enhance_batch(self.model, [inp.astype(np.float32)], self.device)[0]
        return y.astype(np.float64)
