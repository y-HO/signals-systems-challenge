"""음성 잡음 제거 모델 공용 모듈 (추론·학습·평가 공통).

모델 코드 출처: ClearerVoice-Studio (Apache-2.0, commit 6b3774d)
  - se/mossformer_gan/ : MossFormerGAN-SE-16K 생성기 (SyncANet)
  - se/frcrn/          : FRCRN-SE-16K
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
        from .mossformer_gan.generator import SyncANet
        self.net = SyncANet(num_channel=64, num_features=self.N_FFT // 2 + 1)
        self.register_buffer("window", torch.hamming_window(self.WIN, periodic=True), persistent=False)

    def load_pretrained(self, sd):
        self.net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)

    def compress(self, x):
        spec = torch.stft(x, self.N_FFT, self.HOP, self.WIN, window=self.window, center=True, return_complex=True)
        mag = (spec.abs() + 1e-12) ** self.COMP
        ph = torch.angle(spec)
        return torch.stack([mag * torch.cos(ph), mag * torch.sin(ph)], 1).permute(0, 1, 3, 2)  # (B,2,T,F)

    def forward(self, x):
        T = x.shape[-1]
        nf = torch.sqrt(T / (torch.sum(x ** 2, dim=-1, keepdim=True) + 1e-8))
        real, imag = self.net(self.compress(x * nf))
        spec_c = torch.complex(real, imag).permute(0, 1, 3, 2).squeeze(1)
        mag = (spec_c.abs() + 1e-12) ** (1.0 / self.COMP)
        spec = torch.polar(mag, torch.angle(spec_c))
        y = torch.istft(spec, self.N_FFT, self.HOP, self.WIN, window=self.window, center=True, length=T)
        return y / nf


class FRCRNWrap(nn.Module):
    """FRCRN (DCCRN 기반 complex U-Net 2단, 640 Hann, hop 320)."""

    def __init__(self):
        super().__init__()
        from .frcrn.frcrn import DCCRN
        self.net = DCCRN(complex=True, model_complexity=45, model_depth=14, log_amp=False,
                         padding_mode="zeros", win_len=640, win_inc=320, fft_len=640, win_type="hanning")

    def load_pretrained(self, sd):
        self.net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)

    def forward(self, x):
        T = x.shape[-1]
        out = self.net(x)[1]  # (B, T')
        if out.shape[-1] < T:
            out = torch.nn.functional.pad(out, (0, T - out.shape[-1]))
        return out[..., :T]


ARCHS = {"mossformergan": MossFormerGANWrap, "frcrn": FRCRNWrap}


def load_model(path, device="cpu", arch=None):
    """체크포인트 형식: {'arch': str, 'model': state_dict} (사전학습 원본은 arch 없음 -> 인자로 지정)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", arch)
    if arch is None:
        raise ValueError("arch를 알 수 없습니다 (--arch 지정)")
    model = ARCHS[arch]()
    model.load_pretrained(ck["model"])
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
    except RuntimeError as e:  # 예: macOS GPU 감시(타임아웃)로 MPS 명령이 취소된 경우 -> CPU로 재계산
        if device.type == "cpu":
            raise
        print(f"[warn] {device} 실패, CPU로 재시도: {str(e).splitlines()[0][:80]}")
        if id(model) not in _CPU_COPY:
            import copy
            _CPU_COPY[id(model)] = copy.deepcopy(model).cpu().eval()
        y = _CPU_COPY[id(model)](x).float()
    return y.numpy()
