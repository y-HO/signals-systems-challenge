"""MossFormerGAN-SE 16k 파인튜닝 (동적 혼합 + 외부 잡음 증강).

python train.py --init weights/mossformergan_pretrained.pt --out exp/ft1 --steps 3000

데이터
- 음성: train/clean (1,296개, 3초)
- 잡음 풀: train 잡음 (noisy - clean) + data/ext/noise/*.wav (DEMAND, ESC-50 등, scripts/prepare_noise.py)
- 매 스텝: p_orig 확률로 train 원본 (noisy, clean) 쌍, 나머지는 clean + 무작위 잡음 (SNR U[-5, 20] dB)
손실 (CMGAN 계열): 압축 스펙트럼 RI + 크기 MSE + 파형 L1
"""

import argparse
import csv
import glob
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 최상위
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")  # data/train, data/validation
EXT = os.path.join(
    DATA, "ext"
)  # 외부 잡음, 처음 보는 잡음 검증셋, 사전학습 원본 가중치

from src.enhance import get_device, load_model, save_model
from evaluate import evaluate, read_rows, summarize

SR = 16000


def load_wav(p):
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, p
    return x


def synth_noise(rng, L, sr=SR):
    """인공 잡음 생성 (학습용). 무작위 색 잡음, 조화 험, 톤 묶음, 처프, 충격음, 진폭 변조 잡음."""
    from scipy.signal import lfilter

    t = np.arange(L) / sr
    w = rng.standard_normal(L)
    kind = rng.integers(6)
    if kind == 0:  # 무작위 스펙트럼 기울기 색 잡음 (주파수 영역에서 1/f^a)
        a = rng.uniform(-1.0, 2.0)
        W = np.fft.rfft(w)
        f = np.maximum(np.arange(len(W)), 1)
        x = np.fft.irfft(W / f ** (a / 2), L)
    elif kind == 1:  # 조화 험 (기본 주파수 무작위)
        f0 = rng.uniform(40, 400)
        K = int(min(30, 7000 // f0))
        x = sum(
            rng.uniform(0.1, 1)
            / k
            * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3))
            for k in range(1, K + 1)
        )
    elif kind == 2:  # 비조화 톤 묶음
        x = sum(
            rng.uniform(0.2, 1) * np.sin(2 * np.pi * rng.uniform(100, 7000) * t)
            for _ in range(rng.integers(1, 6))
        )
    elif kind == 3:  # 처프 (오르내림)
        f1, f2 = rng.uniform(100, 7000, size=2)
        x = np.sin(2 * np.pi * (f1 * t + (f2 - f1) / (2 * t[-1]) * t**2))
    elif kind == 4:  # 충격음
        x = np.zeros(L)
        n = int(rng.uniform(0.002, 0.05) * sr)
        for st in rng.integers(0, L - n, size=rng.integers(3, 60)):
            x[st : st + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (n / 5))
    else:  # 진폭 변조 대역 잡음
        b = rng.uniform(0.05, 0.95)
        x = lfilter([1 - b], [1, -b], w) if rng.random() < 0.5 else w
        x = x * (1 + rng.uniform(0.3, 1) * np.sin(2 * np.pi * rng.uniform(0.3, 12) * t))
    return (x + rng.uniform(0, 0.1) * w * np.std(x)).astype(np.float32)


class Mixer:
    p_synth = 0.0  # 인공 잡음 비율 (train_gan.py --p_synth)

    def __init__(self, data, seg, p_orig, snr_lo, snr_hi, noise_dirs, seed=0):
        self.rng = np.random.default_rng(seed)
        rows = read_rows(data, "train")
        self.clean = [load_wav(os.path.join(data, r["clean_path"])) for r in rows]
        self.noisy = [load_wav(os.path.join(data, r["noisy_path"])) for r in rows]
        self.noise = [n - c for n, c in zip(self.noisy, self.clean)]
        ext = []
        for d in noise_dirs:
            for p in sorted(glob.glob(os.path.join(d, "**", "*.wav"), recursive=True)):
                x = load_wav(p)
                if len(x) >= SR and np.std(x) > 1e-4:
                    ext.append(x)
        self.ext = ext
        print(
            f"[data] speech={len(self.clean)} train_noise={len(self.noise)} ext_noise={len(ext)}"
        )
        self.seg, self.p_orig, self.lo, self.hi = seg, p_orig, snr_lo, snr_hi

    def _crop(self, x, L):
        if len(x) < L:
            x = np.tile(x, int(np.ceil(L / len(x))))
        s = self.rng.integers(0, len(x) - L + 1)
        return x[s : s + L]

    def sample(self):
        L = self.seg
        i = self.rng.integers(len(self.clean))
        if self.rng.random() < self.p_orig:
            s = self.rng.integers(0, len(self.clean[i]) - L + 1)
            c, n = self.clean[i][s : s + L], self.noisy[i][s : s + L]
            g = 10 ** (self.rng.uniform(-6, 6) / 20)
            return n * g, c * g
        c = self._crop(self.clean[i], L)
        if self.rng.random() < self.p_synth:
            nz = synth_noise(self.rng, L)
        elif self.ext and self.rng.random() < 0.6:
            nz = self._crop(self.ext[self.rng.integers(len(self.ext))], L)
        else:
            nz = self._crop(self.noise[self.rng.integers(len(self.noise))], L)
        if self.rng.random() < 0.2:  # 두 잡음 섞기
            pool = self.ext if self.ext else self.noise
            nz2 = self._crop(pool[self.rng.integers(len(pool))], L)
            nz = nz + nz2 * (np.std(nz) / (np.std(nz2) + 1e-8)) * self.rng.uniform(
                0.3, 1.0
            )
        snr = self.rng.uniform(self.lo, self.hi)
        ps, pn = np.mean(c**2) + 1e-10, np.mean(nz**2) + 1e-10
        nz = nz * np.sqrt(ps / (pn * 10 ** (snr / 10)))
        mix = c + nz
        g = 10 ** (self.rng.uniform(-30, -15) / 20) / (np.sqrt(np.mean(mix**2)) + 1e-8)
        mix, c = mix * g, c * g
        peak = np.max(np.abs(mix))
        if peak > 0.99:
            mix, c = mix / peak * 0.99, c / peak * 0.99
        return mix.astype(np.float32), c.astype(np.float32)

    def batch(self, B):
        xs, ys = zip(*[self.sample() for _ in range(B)])
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


_WIN = {}


def comp_spec(x, n_fft=400, hop=100, c=0.3):
    key = (n_fft, x.device)
    if key not in _WIN:
        _WIN[key] = torch.hann_window(n_fft, device=x.device)
    S = torch.stft(
        x, n_fft, hop, n_fft, window=_WIN[key], center=True, return_complex=True
    )
    mag = (S.abs() + 1e-8) ** c
    return mag, mag * torch.exp(1j * torch.angle(S))


def loss_fn(model, x, y):
    """CMGAN 계열 손실: 압축(0.3승) 크기 MSE + 압축 복소 MSE + 파형 L1. 입력 RMS로 정규화해 크기 불변."""
    g = 1.0 / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * 0.05
    x, y = x * g, y * g
    yh = model(x)
    l_mag = l_ri = 0.0
    for n_fft, hop in [(400, 100), (1024, 256)]:
        m1, c1 = comp_spec(yh, n_fft, hop)
        m2, c2 = comp_spec(y, n_fft, hop)
        l_mag = l_mag + F.mse_loss(m1, m2)
        l_ri = l_ri + F.mse_loss(torch.view_as_real(c1), torch.view_as_real(c2))
    l_t = F.l1_loss(yh, y) * 20
    return 0.7 * l_mag + 0.3 * l_ri + 0.2 * l_t, (l_mag.item(), l_ri.item(), l_t.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init",
        default=os.path.join(EXT, "pretrained", "mossformergan_pretrained.pt"),
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument(
        "--noise_dirs",
        nargs="*",
        default=[os.path.join(EXT, "noise", "train")],
    )
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seg", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--p_orig", type=float, default=0.3)
    ap.add_argument("--snr", type=float, nargs=2, default=[-5, 20])
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--val_split", default="validation")
    ap.add_argument("--val_data", default=None)
    ap.add_argument(
        "--freeze_blocks",
        type=int,
        default=-1,
        help="mossformergan: 앞쪽 N개 블록(+인코더) 고정",
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(
        vars(a),
        open(os.path.join(a.out, "args.json"), "w"),
        indent=1,
        ensure_ascii=False,
    )
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = get_device(a.device)
    model = load_model(a.init, dev, a.arch)
    mixer = Mixer(
        a.data, int(a.seg * SR), a.p_orig, a.snr[0], a.snr[1], a.noise_dirs, a.seed
    )
    params = list(model.parameters())
    if a.freeze_blocks >= 0 and hasattr(model, "trainable_parameters"):
        model.freeze_blocks = a.freeze_blocks
        params = model.trainable_parameters()
        for p in model.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
    print(
        f"[model] {model.arch} trainable params {sum(p.numel() for p in params)/1e6:.2f}M",
        flush=True,
    )
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 100)
        * (0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)) * 0.9 + 0.1),
    )
    log = open(os.path.join(a.out, "log.txt"), "a")
    best = -1
    if a.eval_every:
        model.eval()
        s = summarize(
            evaluate(
                model,
                dev,
                a.val_data or a.data,
                a.val_split,
                batch=1,
                limit=a.eval_limit,
            )
        )
        best = s["pesq"]
        msg = f"step 0 val PESQ={s['pesq']:.4f} SNR={s['snr']:.2f}"
        print(msg)
        log.write(msg + "\n")
        log.flush()
        save_model(model, os.path.join(a.out, "best.pt"))
    t0 = time.time()
    acc = []
    for step in range(1, a.steps + 1):
        model.train()
        x, y = mixer.batch(a.batch)
        x, y = x.to(dev), y.to(dev)
        loss, parts = loss_fn(model, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        acc.append(loss.item())
        if step % 50 == 0:
            msg = f"step {step} loss={np.mean(acc):.4f} mag/ri/t={parts[0]:.4f}/{parts[1]:.4f}/{parts[2]:.4f} lr={sched.get_last_lr()[0]:.2e} {(time.time()-t0)/step:.2f}s/step"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            acc = []
        if a.eval_every and step % a.eval_every == 0:
            model.eval()
            s = summarize(
                evaluate(
                    model,
                    dev,
                    a.val_data or a.data,
                    a.val_split,
                    batch=1,
                    limit=a.eval_limit,
                )
            )
            msg = f"step {step} val PESQ={s['pesq']:.4f} SNR={s['snr']:.2f}"
            save_model(model, os.path.join(a.out, "last.pt"))
            if s["pesq"] > best:
                best = s["pesq"]
                save_model(model, os.path.join(a.out, "best.pt"))
                msg += " *best"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    save_model(model, os.path.join(a.out, "last.pt"))


if __name__ == "__main__":
    main()
