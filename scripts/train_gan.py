"""MossFormerGAN-SE-16K 파인튜닝 (GPU용, Colab에서 실행). 공식 학습 레시피(ClearerVoice-Studio
train/speech_enhancement, MossFormerGAN_SE_16K.yaml)를 따르되 데이터는 동적 혼합으로 만든다.

생성기 손실 = 0.1·압축 RI MSE + 0.9·압축 크기 MSE + 0.2·파형 L1 + 0.05·(D(clean, enh) − 1)²
판별기 손실 = (D(clean, clean) − 1)² + (D(clean, enh) − PESQ_norm)²   (PESQ_norm = (PESQ−1)/3.5, MetricGAN)
  * 공식 코드의 power_uncompress(labels_real, pred_imag) 오타는 (pred_real, pred_imag)로 고쳐서 사용

python scripts/train_gan.py --out runs/gan1 --steps 20000 --batch 4
  --resume 하면 out/ckpt_last.pt 에서 이어서 학습 (Colab 끊김 대비)
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from pesq import pesq

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 최상위
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")  # data/train, data/validation
EXT = os.path.join(
    DATA, "ext"
)  # 외부 잡음, 처음 보는 잡음 검증셋, 사전학습 원본 가중치

from evaluate import evaluate, summarize
from src.enhance import get_device, load_model, save_model
from src.models.mossformer_gan.discriminator import Discriminator
from train import Mixer


def _pesq_one(args):
    c, y = args
    try:
        return pesq(16000, c, y, "wb")
    except Exception:
        return -1.0


def comp(wrap, x):
    """(B,T) -> 압축 복소 스펙트럼 (B,1,F,T) real, imag"""
    spec = torch.stft(
        x,
        wrap.N_FFT,
        wrap.HOP,
        wrap.WIN,
        window=wrap.window,
        center=True,
        return_complex=True,
    )
    mag = (spec.abs() + 1e-12) ** wrap.COMP
    ph = torch.angle(spec)
    return (mag * torch.cos(ph)).unsqueeze(1), (mag * torch.sin(ph)).unsqueeze(1)


def gen_forward(wrap, x, y):
    T = x.shape[-1]
    c = torch.sqrt(T / (torch.sum(x**2, -1, keepdim=True) + 1e-8))
    x, y = x * c, y * c
    xr, xi = comp(wrap, x)
    inp = torch.cat([xr, xi], 1).permute(0, 1, 3, 2)  # (B,2,T,F)
    pr, pi = wrap._net_forward(inp)
    pr, pi = pr.permute(0, 1, 3, 2), pi.permute(0, 1, 3, 2)  # (B,1,F,T)
    yr, yi = comp(wrap, y)
    pmag = torch.sqrt(pr**2 + pi**2 + 1e-12)
    ymag = torch.sqrt(yr**2 + yi**2 + 1e-12)
    spec_c = torch.complex(pr, pi).squeeze(1)
    spec = torch.polar((spec_c.abs() + 1e-12) ** (1 / wrap.COMP), torch.angle(spec_c))
    yhat = torch.istft(
        spec, wrap.N_FFT, wrap.HOP, wrap.WIN, window=wrap.window, center=True, length=T
    )
    return dict(pr=pr, pi=pi, yr=yr, yi=yi, pmag=pmag, ymag=ymag, yhat=yhat, y=y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init",
        default=os.path.join(EXT, "pretrained", "mossformergan_pretrained.pt"),
    )
    ap.add_argument(
        "--disc",
        default=os.path.join(EXT, "pretrained", "mossformergan_pretrained.disc.pt"),
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--ext", default=EXT, help="val_unseen 이 있는 폴더 (data/ext)")
    ap.add_argument(
        "--noise_dirs",
        nargs="*",
        default=[os.path.join(EXT, "noise", "train")],
    )
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seg", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_disc", type=float, default=1e-4)
    ap.add_argument("--p_orig", type=float, default=0.3)
    ap.add_argument("--p_synth", type=float, default=0.0, help="인공 잡음 비율")
    ap.add_argument("--snr", type=float, nargs=2, default=[-5, 20])
    ap.add_argument("--gan_w", type=float, default=0.05)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--freeze_blocks", type=int, default=-1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--resume_from",
        default=None,
        help="다른 곳(예: 이전 Kaggle 실행 결과)의 ckpt_last.pt 에서 이어 학습",
    )
    ap.add_argument(
        "--max_hours",
        type=float,
        default=None,
        help="이 시간이 지나면 검증·저장 후 종료 (Kaggle 12시간 제한 대비)",
    )
    ap.add_argument(
        "--eval_limit", type=int, default=None, help="빠른 점검용: 검증 파일 수 제한"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(
        vars(a),
        open(os.path.join(a.out, "args.json"), "w"),
        indent=1,
        ensure_ascii=False,
    )
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = get_device(a.device)

    G = load_model(a.init, dev, "mossformergan")
    G.freeze_blocks = a.freeze_blocks
    params = G.trainable_parameters()
    D = Discriminator(ndf=16).to(dev)
    if os.path.exists(a.disc):
        dk = torch.load(a.disc, map_location="cpu", weights_only=False)
        dk = dk.get("discriminator", dk.get("D", dk))
        D.load_state_dict(
            {k.replace("module.", ""): v for k, v in dk.items()}, strict=False
        )
        print("[disc] pretrained loaded")
    optG = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-5)
    optD = torch.optim.AdamW(D.parameters(), lr=a.lr_disc, weight_decay=1e-5)
    lam = lambda s: min(1.0, (s + 1) / 200) * (
        0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05
    )
    schG = torch.optim.lr_scheduler.LambdaLR(optG, lam)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, lam)
    start, best = 0, -1.0
    last = os.path.join(a.out, "ckpt_last.pt")
    src = (
        a.resume_from
        if a.resume_from and os.path.exists(a.resume_from)
        else (last if a.resume and os.path.exists(last) else None)
    )
    if src:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        G.net.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"])
        optD.load_state_dict(ck["optD"])
        schG.load_state_dict(ck["schG"])
        schD.load_state_dict(ck["schD"])
        start, best = ck["step"], ck["best"]
        print(f"[resume] step {start}, best {best:.4f}")

    mixer = Mixer(
        a.data,
        int(a.seg * 16000),
        a.p_orig,
        a.snr[0],
        a.snr[1],
        a.noise_dirs,
        a.seed + start,
    )
    mixer.p_synth = a.p_synth
    import multiprocessing as mp

    pool = ProcessPoolExecutor(
        max_workers=max(2, min(8, os.cpu_count() or 2)),
        mp_context=mp.get_context("spawn"),
    )
    log = open(os.path.join(a.out, "log.txt"), "a")

    def validate(step):
        G.eval()
        s1 = summarize(evaluate(G, dev, a.data, "validation", limit=a.eval_limit))
        s2 = summarize(
            evaluate(
                G,
                dev,
                a.ext,
                "val_unseen",
                limit=a.eval_limit,
            )
        )
        score = 0.5 * (s1["pesq"] + s2["pesq"])
        msg = (
            f"step {step} VAL pesq={s1['pesq']:.4f} snr={s1['snr']:.2f} | UNSEEN pesq={s2['pesq']:.4f} "
            f"snr={s2['snr']:.2f} | score={score:.4f}"
        )
        return score, msg

    if start == 0:
        score, msg = validate(0)
        best = score
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        save_model(G, os.path.join(a.out, "best.pt"), step=0, msg=msg)

    t0 = time.time()
    acc = []
    t_start = time.time()
    for step in range(start + 1, a.steps + 1):
        time_up = (
            a.max_hours is not None and (time.time() - t_start) > a.max_hours * 3600
        )
        G.train()
        D.train()
        x, y = mixer.batch(a.batch)
        x, y = x.to(dev), y.to(dev)
        try:
            o = gen_forward(G, x, y)
            ones = torch.ones(x.shape[0], device=dev)
            l_gan = F.mse_loss(D(o["ymag"], o["pmag"]).flatten(), ones)
            l_mag = F.mse_loss(o["pmag"], o["ymag"])
            l_ri = F.mse_loss(o["pr"], o["yr"]) + F.mse_loss(o["pi"], o["yi"])
            l_t = torch.mean(torch.abs(o["yhat"] - o["y"]))
            lossG = 0.1 * l_ri + 0.9 * l_mag + 0.2 * l_t + a.gan_w * l_gan
            if not torch.isfinite(lossG):
                print("nan loss, skip")
                continue
            optG.zero_grad(set_to_none=True)
            lossG.backward()
        except torch.OutOfMemoryError:
            # GPU 메모리 부족: 배치를 절반으로 줄이고 계속
            o = lossG = None
            optG.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if a.batch == 1:
                raise
            a.batch //= 2
            print(f"[oom] batch -> {a.batch}", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        optG.step()
        schG.step()

        yh = o["yhat"].detach().cpu().numpy().astype(np.float64)
        yc = o["y"].detach().cpu().numpy().astype(np.float64)
        ps = np.array(list(pool.map(_pesq_one, list(zip(yc, yh)))))
        if (ps > 0).all():
            pn = torch.tensor((ps - 1) / 3.5, dtype=torch.float32, device=dev)
            lossD = F.mse_loss(D(o["ymag"], o["ymag"]).flatten(), ones) + F.mse_loss(
                D(o["ymag"], o["pmag"].detach()).flatten(), pn
            )
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 10.0)
            optD.step()
        schD.step()
        acc.append(
            [
                lossG.item(),
                l_mag.item(),
                l_ri.item(),
                l_t.item(),
                l_gan.item(),
                float(ps.mean()),
            ]
        )

        if step % 50 == 0:
            m = np.mean(acc, 0)
            acc = []
            msg = (
                f"step {step} G={m[0]:.4f} mag={m[1]:.4f} ri={m[2]:.4f} t={m[3]:.4f} gan={m[4]:.4f} "
                f"trainPESQ={m[5]:.3f} lr={schG.get_last_lr()[0]:.2e} {(time.time()-t0)/(step-start):.2f}s/step"
            )
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if step % a.eval_every == 0 or step == a.steps or time_up:
            score, msg = validate(step)
            if score > best:
                best = score
                save_model(G, os.path.join(a.out, "best.pt"), step=step, msg=msg)
                msg += " *best"
            save_model(G, os.path.join(a.out, f"step{step}.pt"), step=step, msg=msg)
            torch.save(
                {
                    "G": G.net.state_dict(),
                    "D": D.state_dict(),
                    "optG": optG.state_dict(),
                    "optD": optD.state_dict(),
                    "schG": schG.state_dict(),
                    "schD": schD.state_dict(),
                    "step": step,
                    "best": best,
                },
                last + ".tmp",
            )
            os.replace(last + ".tmp", last)
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            if time_up:
                print(f"[time] {a.max_hours}h 경과, 종료", flush=True)
                break


if __name__ == "__main__":
    main()
