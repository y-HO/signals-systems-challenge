# 음성 잡음 제거 (2차 챌린지) · 10사기

| 항목 | 내용 |
| --- | --- |
| 팀명 | 10사기 |
| 브랜치 | `finetuned-deep` |
| 커밋 | `finetuned-deep` 브랜치의 마지막 커밋 |
| Validation (164개) | PESQ-WB **4.170** / SNR **29.70 dB** |

## 방법 요약

1. **잡음 데이터와 비교해서 먼저 빼기**
   train 잡음과 공개 잡음 데이터(NOISEX-92, Nonspeech)를 모아 두고, 입력에 섞인 잡음과 가장 비슷한 부분을 찾아 먼저 뺍니다.
   비슷한 잡음을 못 찾으면 이 단계는 건너뜁니다.
2. **딥러닝으로 남은 잡음 제거**
   MossFormerGAN-SE-16K 모델을 우리 train 데이터와 여러 외부 잡음(ESC-50, WHAM!, DEMAND)으로 추가 학습해서 사용했습니다.

## 설치

### 1. 준비물

- Python 3.10 이상 (테스트: Python 3.13, macOS Apple M1)
- Git, Git LFS (모델 가중치를 받는 데 필요)

Git LFS가 없다면 먼저 설치합니다.

```bash
# macOS
brew install git-lfs

# Ubuntu
sudo apt install git-lfs
```

```bash
git lfs install
```

### 2. 코드와 가중치 받기

```bash
git clone <저장소 주소>
cd <저장소 폴더>
git checkout finetuned-deep
git lfs pull
```

`weights/` 폴더가 아래 크기 정도면 정상입니다. 몇백 바이트밖에 안 되면 `git lfs pull`을 다시 실행해 주세요.

| 파일 | 크기 |
| --- | --- |
| `weights/model.pt` | 약 13 MB |
| `weights/noise_library/` | 약 91 MB |
| `weights/noise_library_ext/` | 약 101 MB |

### 3. 패키지 설치

가상환경을 만들어 설치하는 것을 권장합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 실행 방법

### 1. 입력 파일 넣기

잡음을 제거할 WAV 파일을 `input/` 폴더에 넣습니다. (16 kHz, 모노)

```
input/
├── xxx_noisy.wav
├── yyy_noisy.wav
└── ...
```

### 2. 실행

```bash
python denoise.py
```

### 3. 결과 확인

- `output/` 폴더에 입력과 **같은 파일명**으로 결과 WAV가 하나씩 저장됩니다. (폴더는 자동으로 만들어집니다)
- 출력은 입력과 같은 샘플링 주파수, 채널 수, 샘플 수를 유지합니다.
- 실행 중 인터넷 다운로드는 없고, 경로는 모두 저장소 폴더 기준입니다.

### 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--input` | `input` | 입력 폴더 |
| `--output` | `output` | 출력 폴더 |
| `--device` | `auto` | `auto`(CUDA → MPS → CPU 순으로 자동 선택), `cuda`, `mps`, `cpu` |

```bash
python denoise.py --input 내입력폴더 --output 내출력폴더 --device cpu
```

### 처리 시간과 메모리

- 3초 파일 1개당 Apple M1에서 약 8초 (CUDA GPU에서는 더 빠름)
- 메모리 최대 약 6 GB

## Validation 점수 확인

배포된 `validation/` 폴더(`samples.csv`, `noisy/`, `clean/`)를 `data/validation/`에 두고 실행합니다.

```bash
python scripts/evaluate.py
```

마지막 줄에 전체 평균 PESQ-WB와 SNR이 나옵니다.

| 방법 | PESQ-WB | SNR (dB) |
| --- | --- | --- |
| Noisy 입력 | 1.395 | 9.63 |
| 사전학습 모델만 사용 | 3.135 | 18.94 |
| 공개 모델 + 잡음 비교 (개선 전) | 3.883 | 25.31 |
| **이번 제출** | **4.170** | **29.70** |

학습에 쓰지 않은 잡음으로 따로 만든 검증셋에서도 확인했습니다.

| 검증셋 | 개선 전 | 이번 제출 |
| --- | --- | --- |
| 처음 보는 잡음 (164개) | 2.934 | 3.041 |
| 여러 잡음을 섞은 테스트 (328개) | 3.011 | 3.392 |

## 학습 설정

- 출발점: ClearerVoice-Studio의 MossFormerGAN-SE-16K 공개 가중치
- 데이터: train 음성에 train 잡음과 외부 잡음(ESC-50, WHAM!, DEMAND)을 매번 새로 섞음 (SNR −5 ~ 20 dB)
- 학습: Kaggle GPU(T4)에서 약 11시간, 1000스텝마다 검증
- 가중치 선택: 검증 점수가 가장 높은 시점(step 16000)
- 학습 코드: `scripts/train_gan.py`, `notebooks/kaggle_train.ipynb`

## 사용한 외부 자료

| 자료 | 용도 | 출처 |
| --- | --- | --- |
| MossFormerGAN-SE-16K (코드·가중치) | 딥러닝 모델 출발점 | github.com/modelscope/ClearerVoice-Studio (Apache-2.0) |
| NOISEX-92, Nonspeech | 잡음 비교용 데이터 | github.com/speechdnn/Noises, huggingface.co/datasets/s3prl/Nonspeech |
| ESC-50, WHAM!, DEMAND | 학습·검증용 잡음 | ESC-50 GitHub, WHAM! 공식 사이트, DEMAND (Zenodo) |

자세한 실험 기록은 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)에 있습니다.

## 폴더 구성

```
denoise.py         실행 파일 (input/ → output/)
requirements.txt   필요한 패키지
src/               잡음 제거 코드
weights/           모델 가중치, 잡음 데이터 (Git LFS)
scripts/           점수 계산, 학습 코드
notebooks/         Kaggle 학습 노트북
docs/              실험 기록
```
