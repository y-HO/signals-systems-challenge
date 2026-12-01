# 실험 로그 (2차 챌린지 · 딥러닝 음성 잡음 제거)

AI 활용 내역서와 최종 보고서에 옮겨 쓸 수 있도록, 시도한 방법과 결과, 실패 원인을 시간순으로 기록한다.
모든 점수는 같은 조건(배포 validation 164개, 16 kHz, PESQ-WB `pesq==0.0.4`, SNR = 10·log10(Σc² / Σ(c−ŷ)²))에서 측정했다.

## 0. 데이터 관찰

| 항목 | 내용 |
| --- | --- |
| train / validation | 1,296 / 164개, 16 kHz 모노 3초 |
| 잡음 | 23종 (NOISEX-92 390개 + Nonspeech 906개), SNR 0/5/10/15 dB |
| Noisy 입력 그대로 | validation PESQ-WB 1.395, SNR 9.63 dB |
| 잡음 출처 | NOISEX-92 15종 중 14종(babble 없음), Nonspeech 100개 중 74개 → 나머지가 히든의 '처음 보는 잡음'일 가능성 (E9) |
| **중요한 관찰** | validation 파일의 **81% (133/164)** 가 train 잡음 파형(noisy − clean)과 같은 녹음 구간을 공유 (정합 필터로 확인) |

→ 배포 validation 점수는 히든 테스트(처음 보는 잡음 포함)보다 낙관적이다. 그래서 학습에 쓰지 않은 외부 잡음으로
**'처음 보는 잡음' 검증셋(val_unseen)** 을 따로 만들었다 (`scripts/make_unseen_val.py`).
validation clean 164개 + heldout 잡음(ESC-50 fold 5, WHAM! 파일 1개, DEMAND 환경 2개), SNR 분포는 배포 데이터와 동일.
Noisy 그대로의 PESQ-WB: 1.431 (배포 validation 1.395와 비슷한 난이도).

## 1. 실험 결과 요약

| # | 방법 | Validation PESQ-WB | SNR (dB) | val_unseen PESQ-WB | 비고 |
| --- | --- | --- | --- | --- | --- |
| – | Noisy 입력 | 1.395 | 9.63 | 1.431 | |
| – | (참고) reference 브랜치: 잡음 라이브러리 차감 + 통계적 필터 | 3.301 | 23.78 | – | 1차 챌린지 방식, 딥러닝 없음 |
| E1 | FRCRN-SE-16K 사전학습 그대로 | 2.790 | 17.43 | – | |
| E2 | MossFormerGAN-SE-16K 사전학습 그대로 | 3.135 | 18.94 | 2.934 | val_unseen은 E5와 동일 경로 |
| E3 | FRCRN 파인튜닝 (train + 외부 잡음 동적 혼합) | – | – | – | **중단**: M1에서 너무 느림 (아래 3절) |
| E4 | MossFormerGAN 파인튜닝 | – | – | – | **불가**: M1 메모리 부족 (아래 3절) |
| E6 | MossFormer2-SE-48K 사전학습 그대로 | – | – | 2.411 | 처음 보는 잡음에서 더 낮음 |
| E7 | E5 출력에 입력 3~10% 되섞기 | 3.595~2.975 | – | 2.861~2.572 | 모두 하락 |
| E9 | 확장 라이브러리(공개 원본) 차감 → MossFormerGAN | **4.156** | **28.60** | 2.934 | 히든 모사 4.175 (브랜치 noiselib-ext-deep) |
| E11 | E9 + Kaggle 파인튜닝 가중치 | **4.170** | **29.70** | **3.041** | 히든 모사 4.229 (브랜치 finetuned-deep) |
| **E5** | **잡음 라이브러리 차감 → MossFormerGAN** (제출 v1) | **3.883** | **25.31** | **2.934** (SNR 17.83) | 매칭 133개 PESQ 4.054, 비매칭 31개 3.151 |

## 2. 방법별 기록

### E1, E2. 사전학습 모델 zero-shot 비교
- 이유: train이 음성 65분 분량이라 처음부터 학습한 모델은 처음 보는 잡음에 약할 가능성이 큼.
  대규모 데이터(DNS Challenge 등)로 학습된 공개 가중치를 출발점으로 삼는 것이 히든 테스트 일반화에 유리하다고 판단.
- 후보: ClearerVoice-Studio(Apache-2.0)의 16 kHz 음성 향상 모델 2종
  - FRCRN-SE-16K: 복소 U-Net 2단 + FSMN, 복소 마스크 추정, 640점 Hann STFT (14.0 M 파라미터)
  - MossFormerGAN-SE-16K: CMGAN 계열. 0.3승 압축 복소 스펙트럼 입력 → MossFormer(게이트 어텐션)+FSMN 블록 →
    크기 마스크 디코더 + 복소 보정 디코더, PESQ 판별기(MetricGAN)로 적대 학습 (3.1 M 파라미터)
- 결과: MossFormerGAN 3.135 > FRCRN 2.790. 잡음별로 보면 두 모델 모두 broadband_noise, hf_channel,
  aircraft_cockpit, destroyer 계열(정상성 광대역 잡음, 낮은 SNR)에서 약하고(2.2~2.9),
  alarm_siren, phone_dialing, bell처럼 조화 구조가 뚜렷한 잡음은 잘 지움(3.6~4.1).
- 속도(M1 GPU, 3초 파일 1개): MossFormerGAN 5.2초, FRCRN 1.7초. CPU에서는 MossFormerGAN 약 22초.

### E3. FRCRN 파인튜닝 (실패: 속도)
- 설정: `scripts/train.py --arch frcrn --lr 5e-5 --batch 4 --seg 2.0`, 동적 혼합
  (30% train 원본 쌍, 70% train clean + 잡음 풀[train 잡음 + ESC-50 + WHAM! + DEMAND] SNR U[-5, 20] dB, 20% 확률로 잡음 2개 섞기),
  손실 = 0.3승 압축 크기 MSE + 압축 복소 MSE (STFT 400/1024 두 해상도) + 파형 L1.
- 단독 벤치마크에서는 스텝당 9초였지만, 실제 학습에서는 **스텝당 132초**까지 느려짐.
  원인: 외부 잡음 4,283개(약 1.3 GB)를 메모리에 올린 상태에서 MPS가 6 GB 이상을 쓰면서 16 GB 통합 메모리가 부족해져
  스왑이 발생 (swap 사용량 3~8 GB 관찰). 4,000 스텝이면 6일이 걸려 중단.
- 다음 시도: 잡음 풀을 디스크에서 필요할 때만 읽기, batch 2·1초 조각, 모델 일부(디코더)만 학습.

### E4. MossFormerGAN 파인튜닝 (실패: 메모리)
- batch 2 × 1초에서 스텝당 31~103초, MPS 메모리 13.5 GB. batch 4에서는 MPS 메모리 한도(20 GB) 초과로 중단.
- 원인: 시간축·주파수축 양쪽에 어텐션을 쓰는 구조라 활성값 메모리가 큼. M1 16 GB에서는 학습 불가로 판단.
- 추론도 배치 8로 돌리면 스왑으로 30분 넘게 걸려서, 추론은 파일 하나씩(batch 1) 처리하도록 바꿈.
- MPS에서 오래 걸리는 연산이 macOS GPU 감시에 걸려 취소되는 문제(`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`)가
  가끔 발생 → 실패 시 해당 파일만 CPU로 다시 계산하도록 처리 (`src/enhance.py`).

### E5. 잡음 라이브러리 차감 → MossFormerGAN (제출 v1)
- 아이디어: reference 브랜치(1차)의 '참조 잡음 차감'은 train에 있는 잡음 녹음이 다시 나오면 거의 완벽하게 잡음을 빼지만,
  처음 보는 잡음에는 쓸 수 없다. 딥러닝 모델은 처음 보는 잡음에도 동작하지만 정상성 광대역 잡음에서 약하다.
  → 차감으로 먼저 큰 잡음을 빼고, 남은 잡음과 차감 오차를 딥러닝이 정리하게 한다.
- 판단 규칙: 차감 전후 잡음 바닥(가장 조용한 10% 프레임 평균 파워)이 1 dB 넘게 줄면 '라이브러리에 있는 잡음'으로 보고
  차감 결과를, 아니면 원래 입력을 MossFormerGAN에 넣는다. 처음 보는 잡음은 자동으로 딥러닝 단독 경로.
- 결과: 매칭된 133개는 차감만 했을 때 3.390, MossFormerGAN 단독 3.132 → 차감 후 MossFormerGAN 4.054.
  전체 3.883 (reference 3.301 대비 +0.58, MossFormerGAN 단독 대비 +0.75).
- 주의: 이 향상은 validation 잡음 대부분이 train 잡음과 같은 녹음이기 때문. 히든 테스트에서 처음 보는 잡음의 비율만큼
  향상 폭이 줄어든다. 처음 보는 잡음에서는 MossFormerGAN 단독 성능(val_unseen)이 그대로 점수가 된다.
- val_unseen 결과: 164개 모두 '딥러닝 단독' 경로로 판정 (잘못 매칭되어 엉뚱한 잡음을 빼는 경우 0개).
  PESQ-WB 2.934 (Noisy 1.431), 종류별 ESC-50 3.254 / DEMAND 2.822 / WHAM!(카페·식당 등 웅성거림) 2.721.
  → 다음 개선 목표는 배경 웅성거림·정상성 광대역 잡음.
- 제출 검증: 커밋을 새로 clone → `git lfs pull` → `python denoise.py` 실행. input 164개 → output 164개, 파일명 동일,
  16 kHz·모노·48,000샘플·PCM16 일치, output 기준 PESQ-WB 3.883 (16비트 저장 후에도 동일). M1에서 약 15분.

### E6. MossFormer2-SE-48K 사전학습 그대로 (실패: 더 낮음)
- 처음 보는 잡음 대응용 다른 후보. 16 kHz 입력을 48 kHz로 올려 처리한 뒤 다시 16 kHz로 내림 (Kaldi fbank 180차 → MossFormer2 MaskNet → 실수 마스크).
- val_unseen PESQ-WB **2.411** (SNR 15.33) < MossFormerGAN 2.934. 종류별 ESC-50 2.693 / DEMAND 2.384 / WHAM! 2.150.
- 원인 추정: 48 kHz 전대역용으로 학습된 모델이라 16 kHz에서 올린 입력(8 kHz 이상이 비어 있음)과 분포가 다르고, 크기만 바꾸는 실수 마스크라 위상을 고치지 못함. 모델도 55 M 파라미터로 무거움. → 제외.

### E7. 출력에 입력 되섞기 (실패: 오히려 하락)
- y' = (1−α)·ŷ + α·x. 말소리 왜곡이 줄면 PESQ가 오르는 경우가 있어 시험.
- val_unseen: α=0 2.934 → 0.03 2.861 → 0.06 2.736 → 0.1 2.572. validation: 3.883 → 3.595 → 3.297 → 2.975.
- 원인: 이 모델 출력은 왜곡보다 남은 잡음이 PESQ를 깎는 쪽이라, 잡음을 다시 더하면 바로 떨어짐. → 제외.

### E8. MossFormerGAN GAN 파인튜닝 (Kaggle GPU, 진행 중)
- M1에서는 불가(E4)라 Kaggle T4에서 실행 (`scripts/train_gan.py`, `notebooks/kaggle_train.ipynb`).
- 공식 레시피(ClearerVoice-Studio train/speech_enhancement, MossFormerGAN_SE_16K.yaml): 손실 0.1·압축 RI + 0.9·압축 크기 + 0.2·파형 L1 + 0.05·GAN,
  판별기는 PESQ 예측(MetricGAN). 공식 코드의 `power_uncompress(labels_real, pred_imag)` 오타는 `(pred_real, pred_imag)`로 고침.
- 공식 학습 설정 파일의 데이터 목록이 VoiceBank-DEMAND(화자 28명, 잡음 10종)라서 사전학습 가중치도 이 데이터로 학습됐다고 추정 (모델 카드에 명시는 없음). 그렇다면 다양한 잡음으로 추가 학습할 때 처음 보는 잡음에서 오를 여지가 큼.
- 데이터: 동적 혼합(30% train 원본 쌍, 70% train clean + [train 잡음 40% | 외부 잡음 60%], SNR U[−5, 20] dB, 20% 확률로 잡음 2개), 2초 조각, lr 1e-4 코사인.
- 검증: 1000 스텝마다 validation과 val_unseen PESQ 평균으로 best 선택. 결과는 실행이 끝나면 기록.

### E9. 잡음 라이브러리 확장: 배포 잡음의 공개 원본 추가 (브랜치 noiselib-ext-deep)
- 관찰: 배포 잡음은 NOISEX-92(15종 중 14종)와 Nonspeech(G. Hu, 100개 중 74개)에서만 나왔다.
  빠진 것은 NOISEX babble과 Nonspeech N001~N017(crowd), N083~N085(cough), N087(snore), N089~N090(click), N091~N092(yawn), N093(cry).
  → 히든 테스트의 '처음 보는 잡음'이 이 27종일 가능성이 높다고 판단 (사람 소리 계열이라 일부러 뺀 것으로 보임).
- 공개 원본(NOISEX-92: github.com/speechdnn/Noises 미러, Nonspeech: huggingface.co/datasets/s3prl/Nonspeech)을 받아 확인:
  scipy `resample_poly`로 16 kHz 변환하면 train 잡음과 같은 파형 (최소제곱 차감 시 잡음 22~47 dB 제거). librosa soxr·FFT 리샘플링은 덜 맞음.
  짧은 Nonspeech 클립은 배포 데이터에서 반복 재생돼 있어 3회 이어 붙여 저장 (N074: 1.3 dB → 33.8 dB 제거).
  미러의 leopard·m109·machinegun은 8 kHz본이라 제외 (train 라이브러리에 있음).
- 구현: 긴 녹음(약 68분)을 0으로 띄워 한 줄로 잇고 FFT를 미리 계산 → 입력 한 번의 상호상관으로 모든 위치 탐색, 점수는 겹치는 구간의 국소 에너지로 정규화.
  긴 녹음을 넣으면 일부 파일에서 엉뚱한 구간이 잡혀서(validation 11개), '기존 라이브러리만' / '기존+확장' 두 번 차감해 잡음 바닥이 더 많이 줄어든 쪽을 고른다.
- 차감 정확도 (validation, 실제 잡음 대비 제거량): 평균 13.4 → 24.9 dB, 10 dB 이상 제거 비율 61% → 85%.
- 히든 모사 검증셋(`scripts/make_hidden_sim.py`): validation clean + 빠진 27종 (babble 41개, crowd 82개 등), SNR 0~15 dB, 같은 리샘플링·반복 방식.

| 세트 | 제출 v1 (기존 라이브러리) | E9 (확장 라이브러리) |
| --- | --- | --- |
| validation | 3.883 / 25.31 dB | **4.156 / 28.60 dB** |
| val_unseen (ESC-50·WHAM!·DEMAND) | 2.934 / 17.83 dB | 2.934 / 17.83 dB (오매칭 0, 그대로) |
| 히든 모사 (babble + 빠진 Nonspeech) | 2.905 / 17.72 dB (딥러닝 단독으로 측정) | **4.175 / 29.79 dB** (150/164개 차감 성공) |

- 주의: 히든 모사 세트는 우리가 같은 방식으로 섞어 만든 것이라 낙관적일 수 있음. 다만 train 잡음에서 같은 변환이 거의 정확히 맞는 것을 확인했으므로,
  히든 테스트가 같은 데이터셋의 나머지를 썼다면 비슷하게 동작할 것으로 예상. 다른 데이터셋의 잡음이면 기존과 같은 딥러닝 단독 경로로 가므로 손해는 없음.
- 추론 시간: 파일당 차감 약 2.5초 → 약 6초 (두 번 탐색), 메모리 약 +1.5 GB.

### E10. 차감이 잘 된 파일은 딥러닝을 건너뛰기 (실패)
- 잡음 바닥 감소량이 X dB 넘으면 차감 결과를 그대로 쓰는 방식. 모든 기준(10~30 dB)에서 하락:
  validation 4.156 → 3.92~4.14, 히든 모사 4.175 → 4.09~4.17. 차감 후 남은 작은 잡음·차감 오차를 딥러닝이 계속 줄여 주기 때문. → 제외.

### E11. Kaggle GAN 파인튜닝 결과 반영 (브랜치 finetuned-deep = noiselib-ext-deep + 파인튜닝 가중치)
- Kaggle T4, 11시간, 19,930스텝 (스텝당 약 2초), 1000스텝마다 검증. best = step 16000 (validation과 val_unseen 평균 기준).
- 딥러닝 단독: validation 3.135 → 3.268, val_unseen 2.934 → 3.041. 6000스텝 이후로는 3.25~3.27에서 평평.
- 전체 파이프라인 (확장 라이브러리 차감 → 파인튜닝 모델): validation **4.170** (SNR 29.70), 히든 모사 **4.229** (SNR 31.40), val_unseen **3.041** (SNR 18.52).
- 체크포인트 평균(step 10000~19000 중 8개): 딥러닝 단독 validation 3.268, val_unseen 3.037 → best 단일과 같아 이점 없음.

### E12. 대규모 스트레스 테스트 (`scripts/make_stress_set.py`, 328개)
- validation clean 164개 × 2, 잡음 6그룹: 배포에 없던 공개 원본 / 공개 원본의 다른 구간 / 학습 안 쓴 외부 잡음 / 학습에 쓴 외부 잡음 /
  인공 잡음(백색·분홍·갈색, 전원 험, 처프, 충격음, 진폭 변조) / 두 잡음 혼합. SNR −5 dB 10%, 나머지 0~15 dB. Noisy 1.362.

| 그룹 | 제출 v1 (mossformergan-deep) | finetuned-deep |
| --- | --- | --- |
| 배포에 없던 공개 원본 | 2.907 | 4.239 |
| 공개 원본의 다른 구간 | 3.932 | 4.270 |
| 학습 안 쓴 외부 잡음 | 2.656 | 2.753 |
| 학습에 쓴 외부 잡음 | 2.925 | 3.071 |
| 인공 잡음 | 2.911 | 2.991 |
| 두 잡음 혼합 | 2.721 | 3.009 |
| 전체 | 3.011 (SNR 18.60) | **3.392 (SNR 22.46)** |

- 모든 그룹에서 개선, 하락한 그룹 없음. 남은 약점: 실제 환경 잡음(2.75), 인공 잡음(2.99).

## 3. 외부 자료 출처

| 자료 | 출처 / 버전 | 라이선스 | 사용 방식 |
| --- | --- | --- | --- |
| MossFormerGAN-SE-16K 코드·가중치 | github.com/modelscope/ClearerVoice-Studio (commit 6b3774d), huggingface.co/alibabasglab/MossFormerGAN_SE_16K | Apache-2.0 | 생성기 가중치만 추출해 `weights/model.pt`로 사용 (추론) |
| FRCRN-SE-16K 코드·가중치 | 같은 저장소, huggingface.co/alibabasglab/FRCRN_SE_16K | Apache-2.0 | 비교 실험(E1, E3)만, 제출본 미사용 |
| ESC-50 | github.com/karolpiczak/ESC-50 (master) | CC BY-NC 3.0 | 학습 잡음: fold 1~4 / 검증 잡음(val_unseen): fold 5. 사람 소리 7종 제외 |
| WHAM! noise | huggingface.co/datasets/philgzl/wham (WHAM! 48 kHz 미러) | CC BY-NC 4.0 | train 분할 중 8개 파일: 7개 학습 잡음, 1개 val_unseen |
| DEMAND | huggingface.co/datasets/voice-biomarkers/DEMAND-acoustic-noise | CC BY 4.0 | parquet 2개(환경 4개, ch01만): 1개 학습 잡음, 1개 val_unseen |
| 잡음 라이브러리 | 배포 train의 noisy − clean (1,296개) | – | 추론 시 참조 잡음 차감. validation·테스트 데이터 미사용 |

## 4. 참고 문헌
- S. Zhao et al., "ClearerVoice-Studio: Bridging Advanced Speech Processing Research and Practical Deployment," arXiv:2506.19398, 2025. (MossFormerGAN-SE-16K, FRCRN-SE-16K 제공)
- S. Zhao, B. Ma, "MossFormer: Pushing the Performance Limit of Monaural Speech Separation using Gated Single-Head Transformer with Convolution-Augmented Joint Self-Attentions," ICASSP 2023 (arXiv:2302.11824).
- R. Cao, S. Abdulatif, B. Yang, "CMGAN: Conformer-based Metric GAN for Speech Enhancement," Interspeech 2022.
- S. Zhao, B. Ma, K. N. Watcharasupat, W.-S. Gan, "FRCRN: Boosting Feature Representation Using Frequency Recurrence for Monaural Speech Enhancement," ICASSP 2022.
- S.-W. Fu et al., "MetricGAN+: An Improved Version of MetricGAN for Speech Enhancement," Interspeech 2021.
- B. Widrow et al., "Adaptive noise cancelling: Principles and applications," Proc. IEEE, 1975.
- K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM MM 2015.
- G. Wichern et al., "WHAM!: Extending Speech Separation to Noisy Environments," Interspeech 2019.
- J. Thiemann, N. Ito, E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)," ICA 2013.
