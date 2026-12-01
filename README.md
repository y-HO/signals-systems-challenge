# 음성 잡음 제거 · finetuned-deep (2차 챌린지 제출)

참조 잡음 차감(신호처리) + **우리 데이터로 파인튜닝한 MossFormerGAN-SE-16K**(딥러닝) 조합으로 잡음을 제거합니다.

| 항목 | 내용 |
| --- | --- |
| 팀명 | 10사기 |
| 제출 회차 | (작성) |
| 커밋 / 태그 | (제출 시 기입) |
| Validation (164개) | **PESQ-WB 4.170, SNR 29.70 dB** |

## 설치

Python 3.10 이상 (테스트: Python 3.13.9, macOS Apple M1). 가중치는 Git LFS로 올라가 있으니 먼저 LFS를 설치하고 clone 하세요.

```bash
git lfs install
git clone <저장소 주소> && cd <저장소 폴더>
git checkout finetuned-deep
git lfs pull                     # weights/ 아래 가중치·잡음 라이브러리 실제 파일 받기
pip install -r requirements.txt
```

`weights/model.pt` 약 13 MB, `weights/noise_library/` 합계 약 91 MB, `weights/noise_library_ext/` 합계 약 101 MB이면 정상입니다 (수백 바이트면 LFS 포인터만 받아진 것).

## 추론 (제출 형식)

```bash
python denoise.py
```

- `input/`의 모든 WAV → `output/` 바로 아래에 **같은 파일명** WAV 1개씩 저장 (폴더 자동 생성)
- 출력은 입력과 같은 샘플링 주파수·채널 수·샘플 수·비트 형식 (평가 입력: 16 kHz 모노 48,000샘플, PCM16)
- 경로는 모두 이 폴더 기준 상대 경로이고, 실행 중 인터넷 다운로드가 없습니다.

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--input` | `input` | 입력 WAV 폴더 |
| `--output` | `output` | 출력 폴더 |
| `--weights` | `weights/model.pt` | 모델 가중치 |
| `--device` | `auto` | `auto`(CUDA → MPS → CPU 순), `cuda`, `mps`, `cpu` |
| `--no-library` | 꺼짐 | 참조 잡음 차감 없이 딥러닝 단독 |
| `--no-ext` | 꺼짐 | 확장 잡음 라이브러리(공개 원본) 끄기 |

처리 시간(3초 파일 1개): Apple M1 약 8초 (잡음 탐색 약 5초 + 딥러닝 약 3~5초). CUDA GPU에서는 딥러닝 부분이 훨씬 빠릅니다.
파일을 하나씩 처리하며 메모리는 최대 약 6 GB를 씁니다 (M1에서 측정, 잡음 라이브러리 FFT 포함).

## Validation 점수 재현

배포 데이터를 `data/validation/`(`samples.csv`, `noisy/`, `clean/`)에 두고:

```bash
python scripts/evaluate.py --csv work/validation_scores.csv   # 제출 설정
python scripts/evaluate.py --no-library                       # 딥러닝 단독
python scripts/evaluate.py --save work/output_validation      # 복원 WAV도 저장
```

| 방법 | PESQ-WB | SNR (dB) |
| --- | --- | --- |
| Noisy 입력 | 1.395 | 9.63 |
| FRCRN-SE-16K (사전학습 그대로) | 2.790 | 17.43 |
| MossFormerGAN-SE-16K 단독 (`--no-library`) | 3.135 | 18.94 |
| reference 브랜치 (잡음 차감 + 통계적 필터, 딥러닝 없음) | 3.301 | 23.78 |
| 1회차 구성: 잡음 차감 → MossFormerGAN (사전학습) | 3.883 | 25.31 |
| + 확장 잡음 라이브러리 (공개 원본) | 4.156 | 28.60 |
| MossFormerGAN 파인튜닝 단독 (`--no-library`) | 3.268 | 19.43 |
| **제출: 확장 잡음 차감 → 파인튜닝 MossFormerGAN** | **4.170** | **29.70** |

학습에 쓰지 않은 잡음으로 따로 만든 검증셋 점수 (같은 validation 음성 사용):

| 검증셋 | 1회차 구성 | 제출 |
| --- | --- | --- |
| 처음 보는 잡음 (ESC-50 fold 5, WHAM!, DEMAND, 164개) | 2.934 | **3.041** |
| 스트레스 테스트 (잡음 6그룹·SNR −5~15 dB, 328개) | 3.011 | **3.392** |

전체 실험 과정, 실패한 시도와 원인은 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)에 있습니다.

## 알고리즘

```
noisy ──► [1] 참조 잡음 탐색·차감 ──► 잡음 바닥이 1 dB 넘게 줄었나? ──예──► 차감 결과 ─┐
   │                                                     └─아니오─► 원래 입력 ──┤
   │                                                                              ▼
   └──────────────────────────────────────────────────────────►   [2] MossFormerGAN-SE-16K ──► output
```

1. **참조 잡음 차감** (`src/classic/reference.py`, 1차 reference 브랜치 방식): train의 noisy − clean 잡음 파형 1,296개(라이브러리)에서
   FFT 상호상관(정합 필터)으로 입력과 가장 잘 맞는 구간·시간 지연을 찾고(최대 3구간), 구간마다 최소제곱으로 크기를 맞춰 뺍니다.
   차감 전후 잡음 바닥(가장 조용한 10% 프레임의 평균 파워)이 1 dB 넘게 줄었을 때만 차감 결과를 씁니다.
   라이브러리는 두 가지입니다: train 잡음 1,296개(`weights/noise_library/`)와, 배포 잡음의 출처인 공개 원본
   NOISEX-92·Nonspeech를 16 kHz로 바꾼 긴 녹음(`weights/noise_library_ext/`, 약 68분). 두 방식으로 차감해 보고 잡음 바닥이 더 많이 줄어든 쪽을 씁니다.
   라이브러리에 없는 잡음(처음 보는 잡음)은 이 단계를 건너뜁니다.
2. **MossFormerGAN-SE-16K** (`src/models/mossformer_gan/`): 400점 Hamming STFT(hop 100) → 크기 0.3승 압축 복소 스펙트럼 →
   밀집 합성곱 인코더 → 시간축·주파수축 MossFormer(게이트 어텐션) + FSMN 블록 →
   크기 마스크 디코더 + 복소(실수·허수) 보정 디코더 → 압축 해제 → iSTFT. 입력은 RMS로 정규화한 뒤 출력에서 되돌립니다.

## 학습 (파인튜닝)

- 출발점: ClearerVoice-Studio 공개 가중치 (생성기·판별기)
- 데이터: 배포 train을 매번 새로 섞는 동적 혼합. 30%는 train 원본 쌍, 70%는 train clean + 잡음(train 잡음 40% / 외부 잡음 60%: ESC-50 fold 1~4, WHAM! 일부, DEMAND 2개 환경), SNR −5~20 dB, 20%는 잡음 두 개를 섞음
- 손실 (공식 레시피): 0.1·압축 RI MSE + 0.9·압축 크기 MSE + 0.2·파형 L1 + 0.05·GAN. 판별기는 PESQ를 예측하도록 함께 학습 (MetricGAN)
- 설정: Kaggle T4, AdamW lr 1e-4 코사인, 2초 조각, 19,930스텝(11시간). 1000스텝마다 validation과 처음 보는 잡음 세트로 검증
- 가중치 선택: 두 검증셋 PESQ 평균이 가장 높은 step 16000 (딥러닝 단독 validation 3.135 → 3.268, 처음 보는 잡음 2.934 → 3.041)
- 실행: `scripts/train_gan.py`, `notebooks/kaggle_train.ipynb`

## 가중치와 외부 자료

| 파일 | 내용 | 출처 |
| --- | --- | --- |
| `weights/model.pt` | 파인튜닝한 MossFormerGAN-SE-16K 생성기 (step 16000) | 출발점: huggingface.co/alibabasglab/MossFormerGAN_SE_16K, Apache-2.0 |
| `src/models/` | 모델 코드 (MossFormerGAN·FRCRN·MossFormer2, 수정 없이 사용) | github.com/modelscope/ClearerVoice-Studio commit 6b3774d, Apache-2.0 (`LICENSE` 동봉) |
| `weights/noise_library/` | train noisy − clean 잡음 파형 (int16) | 배포 train 데이터만 사용 (`scripts/build_noise_library.py`) |
| `weights/noise_library_ext/` | NOISEX-92 12종, Nonspeech 101개 (16 kHz, int16) | github.com/speechdnn/Noises (NOISEX-92 미러), huggingface.co/datasets/s3prl/Nonspeech (`scripts/build_ext_library.py`) |

학습·검증에 쓴 외부 잡음 데이터(ESC-50, WHAM!, DEMAND)는 용량 때문에 저장소에 넣지 않았고, 출처와 사용 범위는 docs/EXPERIMENTS.md에 정리했습니다.

## 폴더 구성

```
denoise.py              제출용 추론 (input/ -> output/)   ← 조교 실행은 이것만
requirements.txt
README.md
src/                    추론 코드
  pipeline.py             잡음 차감 + 딥러닝 파이프라인
  enhance.py              모델 래퍼 (MossFormerGAN, FRCRN, MossFormer2)
  classic/reference.py    참조 잡음 차감 (정합 필터)
  models/                 모델 구조 코드 (ClearerVoice-Studio, Apache-2.0)
weights/                제출 가중치 (Git LFS)
  model.pt                파인튜닝한 MossFormerGAN-SE-16K
  noise_library/          train 잡음 라이브러리
  noise_library_ext/      공개 원본 잡음 라이브러리
scripts/                평가·학습·데이터 준비
  evaluate.py             Validation PESQ-WB / SNR
  train_gan.py            GAN 파인튜닝 (GPU용, Kaggle·Colab)
  train.py                단순 파인튜닝 + 동적 혼합 데이터 생성기
  prepare_noise.py        외부 잡음(ESC-50, WHAM!, DEMAND) 정리
  make_unseen_val.py      '처음 보는 잡음' 검증셋 생성
  build_noise_library.py  잡음 라이브러리 생성
notebooks/              Kaggle·Colab 학습 노트북
docs/                   CHALLENGE_RULES.md (규칙 요약), EXPERIMENTS.md (실험 로그)

# git에 올리지 않는 폴더
input/  output/         제출 입출력 (조교 형식)
data/                   train/, validation/, ext/(외부 잡음·검증셋·사전학습 원본)
work/                   실험 결과, 업로드용 압축 파일
```
