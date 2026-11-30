"""음성 잡음 제거 모델 공용 모듈 (추론·학습·평가 공통).

모델 코드 출처: ClearerVoice-Studio (Apache-2.0, commit 6b3774d)
  - src/models/mossformer_gan/ : MossFormerGAN-SE-16K 생성기 (SyncANet)
  - src/models/frcrn/          : FRCRN-SE-16K
두 모델 모두 파형 (B, T) -> 파형 (B, T) 로 감싼다.
"""

import numpy as np
import torch
import torch.nn as nn


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MossFormerGANWrap(nn.Module):
    """STFT(400 Hamming, hop 100) -> 0.3승 압축 -> SyncANet -> 압축 해제 -> iSTFT."""

    N_FFT, HOP, WIN, COMP = 400, 100, 400, 0.3

    def __init__(self):
        super().__init__()
        from .models.mossformer_gan.generator import SyncANet

        self.net = SyncANet(num_channel=64, num_features=self.N_FFT // 2 + 1)
        self.register_buffer(
            "window", torch.hamming_window(self.WIN, periodic=True), persistent=False
        )

    def load_pretrained(self, sd):
        self.net.load_state_dict(
            {k.replace("module.", ""): v for k, v in sd.items()}, strict=True
        )

    freeze_blocks = (
        -1
    )  # 학습 시: dense_encoder + 앞쪽 N개 블록을 고정(no_grad)해 메모리 절약. -1이면 전체 학습

    def _net_forward(self, xc):
        """SyncANet.forward 와 동일한 계산. freeze_blocks>=0 이면 앞부분을 기울기 없이 계산."""
        net = self.net
        if self.freeze_blocks < 0 or not torch.is_grad_enabled():
            return net(xc)
        mag = torch.sqrt(xc[:, 0] ** 2 + xc[:, 1] ** 2).unsqueeze(1)
        ph = torch.angle(torch.complex(xc[:, 0], xc[:, 1])).unsqueeze(1)
        with torch.no_grad():
            h = net.dense_encoder(torch.cat([mag, xc], 1))
            for i in range(self.freeze_blocks):
                h = net.blocks[i](h)
        for i in range(self.freeze_blocks, net.n_layers):
            h = net.blocks[i](h)
        out_mag = net.mask_decoder(h) * mag
        c = net.complex_decoder(h)
        return out_mag * torch.cos(ph) + c[:, :1], out_mag * torch.sin(ph) + c[:, 1:2]

    def trainable_parameters(self):
        if self.freeze_blocks < 0:
            return list(self.parameters())
        mods = [
            self.net.blocks[i] for i in range(self.freeze_blocks, self.net.n_layers)
        ]
        mods += [self.net.mask_decoder, self.net.complex_decoder]
        return [p for m in mods for p in m.parameters()]

    def compress(self, x):
        spec = torch.stft(
            x,
            self.N_FFT,
            self.HOP,
            self.WIN,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mag = (spec.abs() + 1e-12) ** self.COMP
        ph = torch.angle(spec)
        return torch.stack([mag * torch.cos(ph), mag * torch.sin(ph)], 1).permute(
            0, 1, 3, 2
        )  # (B,2,T,F)

    def forward(self, x):
        T = x.shape[-1]
        nf = torch.sqrt(T / (torch.sum(x**2, dim=-1, keepdim=True) + 1e-8))
        real, imag = self._net_forward(self.compress(x * nf))
        spec_c = torch.complex(real, imag).permute(0, 1, 3, 2).squeeze(1)
        mag = (spec_c.abs() + 1e-12) ** (1.0 / self.COMP)
        spec = torch.polar(mag, torch.angle(spec_c))
        y = torch.istft(
            spec,
            self.N_FFT,
            self.HOP,
            self.WIN,
            window=self.window,
            center=True,
            length=T,
        )
        return y / nf


class FRCRNWrap(nn.Module):
    """FRCRN (DCCRN 기반 complex U-Net 2단, 640 Hann, hop 320)."""

    def __init__(self):
        super().__init__()
        from .models.frcrn.frcrn import DCCRN

        self.net = DCCRN(
            complex=True,
            model_complexity=45,
            model_depth=14,
            log_amp=False,
            padding_mode="zeros",
            win_len=640,
            win_inc=320,
            fft_len=640,
            win_type="hanning",
        )

    def load_pretrained(self, sd):
        self.net.load_state_dict(
            {k.replace("module.", ""): v for k, v in sd.items()}, strict=True
        )

    def forward(self, x):
        T = x.shape[-1]
        out = self.net(x)[1]  # (B, T')
        if out.shape[-1] < T:
            out = torch.nn.functional.pad(out, (0, T - out.shape[-1]))
        return out[..., :T]


def spec_bins(n_fft):
    return n_fft // 2 + 1


class MossFormer2SE48Wrap(nn.Module):
    """MossFormer2-SE-48K: 16 kHz 입력을 48 kHz로 올려 처리 후 다시 16 kHz로.
    Kaldi fbank(60) + delta + delta-delta (180차) -> MossFormer2 MaskNet -> STFT(1920 Hamming, hop 384) 실수 마스크.
    """

    SR, WIN, HOP, NMEL = 48000, 1920, 384, 60

    def __init__(self):
        super().__init__()
        from .models.mossformer2_se.mossformer2_se_wrapper import TestNet

        self.net = TestNet()
        self.register_buffer(
            "window", torch.hamming_window(self.WIN, periodic=False), persistent=False
        )

    def load_pretrained(self, sd):
        self.net.load_state_dict(
            {k.replace("module.", ""): v for k, v in sd.items()}, strict=True
        )

    def _one(self, a):  # a: (T48,) 48 kHz, 정수 스케일
        import torchaudio

        fb = torchaudio.compliance.kaldi.fbank(
            a[None].cpu(),
            dither=0.0,
            frame_length=self.WIN / self.SR * 1000,
            frame_shift=self.HOP / self.SR * 1000,
            num_mel_bins=self.NMEL,
            sample_frequency=self.SR,
            window_type="hamming",
        )
        d1 = torchaudio.functional.compute_deltas(fb.T)
        d2 = torchaudio.functional.compute_deltas(d1)
        feat = torch.cat([fb, d1.T, d2.T], 1)[None].to(a.device)
        mask = self.net(feat)[-1][0]
        if mask.shape[0] != spec_bins(self.WIN):
            mask = mask.T  # (F, frames)
        spec = torch.stft(
            a,
            self.WIN,
            self.HOP,
            self.WIN,
            window=self.window,
            center=False,
            return_complex=True,
        )
        n = min(spec.shape[-1], mask.shape[-1])
        spec = spec[:, :n] * mask[:, :n]
        return torch.istft(
            spec,
            self.WIN,
            self.HOP,
            self.WIN,
            window=self.window,
            center=False,
            length=a.shape[-1],
        )

    def forward(self, x):
        from scipy.signal import resample_poly

        dev = x.device
        outs = []
        for row in x.detach().cpu().numpy():
            a = (
                torch.from_numpy(resample_poly(row, 3, 1).astype(np.float32)).to(dev)
                * 32768.0
            )
            y = self._one(a).detach().cpu().numpy() / 32768.0
            y = resample_poly(y, 1, 3)[: row.shape[-1]]
            outs.append(np.pad(y, (0, row.shape[-1] - len(y))))
        return torch.from_numpy(np.stack(outs).astype(np.float32)).to(dev)


ARCHS = {
    "mossformergan": MossFormerGANWrap,
    "frcrn": FRCRNWrap,
    "mossformer2se48": MossFormer2SE48Wrap,
}


def load_model(path, device="cpu", arch=None):
    """체크포인트 형식: {'arch': str, 'model': state_dict} (사전학습 원본은 arch 없음 -> 인자로 지정)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", arch)
    if arch is None:
        raise ValueError("arch를 알 수 없습니다 (--arch 지정)")
    model = ARCHS[arch]()
    model.load_pretrained(ck["model"] if "model" in ck else ck)
    model.arch = arch
    return model.to(device).eval()


def save_model(model, path, **extra):
    torch.save({"arch": model.arch, "model": model.net.state_dict(), **extra}, path)


_CPU_COPY = {}


@torch.no_grad()
def enhance_batch(model, wavs, device):
    x = torch.from_numpy(np.stack(wavs).astype(np.float32))
    try:
        y = model(x.to(device)).float().cpu()
    except (
        RuntimeError
    ) as e:  # 예: macOS GPU 감시(타임아웃)로 MPS 명령이 취소된 경우 -> CPU로 재계산
        if device.type == "cpu":
            raise
        print(f"[warn] {device} 실패, CPU로 재시도: {str(e).splitlines()[0][:80]}")
        if id(model) not in _CPU_COPY:
            import copy

            _CPU_COPY[id(model)] = copy.deepcopy(model).cpu().eval()
        y = _CPU_COPY[id(model)](x).float()
    return y.numpy()
