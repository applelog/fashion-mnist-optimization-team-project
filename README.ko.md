<div align="center">

# Fashion-MNIST, NumPy 로 직접 만든 MLP
### 교재 4~6장만 쓸 수 있을 때, 검증 정확도를 실제로 움직이는 것은 무엇인가

[English](README.md) · **한국어**

![python](https://img.shields.io/badge/python-3.8-3776AB?logo=python&logoColor=white)
![numpy only](https://img.shields.io/badge/framework-NumPy%20only-013243?logo=numpy&logoColor=white)
![no GPU](https://img.shields.io/badge/GPU-none-lightgrey)
![val](https://img.shields.io/badge/val-0.9064%20%C2%B1%200.0019-2a78d6)
![test](https://img.shields.io/badge/test%20(t10k)-0.8983-555555)
![competition](https://img.shields.io/badge/competition-tied%201st%20of%2013-eb6834)

13조 · 2026 신경망 팀플 · 김강우 · 유민 · 한민서

</div>

> [!NOTE]
> 이 저장소는 **끝난 연구**다. 규칙이 빡빡한 환경에서 작은 MLP 를 튜닝하는 사람이 참고할 수 있게 남겨 둔다.
> 아래 모든 숫자는 저장소 안 csv 에 그대로 있다. 나쁜 결과는 지우지 않았고, test 데이터로 결정한 것은 하나도 없다.

```text
데이터     Fashion-MNIST, 28×28 흑백, 10 클래스              train 60,000 → train 48,000 / val 12,000 (분할 seed 0)
모델       MultiLayerNetExtend (Affine–ReLU ×3 → Affine–Softmax), [1024, 512, 128], He 초깃값, 드롭아웃 0.3014, 배치 정규화 없음
옵티마이저  Adam lr 1.927e-4 (β1 0.9, β2 0.999), 가중치 감소 9.594e-6, 배치 128, 53 epoch
결과       val 0.9064 ± 0.0019 (seed 3개) · test 0.8983 (t10k, 1회) · Competition 0.91 / 0.82 (13개 조 중 공동 1위)
환경       Python 3.8 · NumPy · matplotlib — 교재의 계층 · 옵티마이저 그대로, 딥러닝 프레임워크 없음, CPU 만
```

## 요약 — 발견 10가지

| # | 발견 | 근거 |
|---|---|---|
| F1 | **옵티마이저보다 그 옵티마이저의 학습률이 중요했다.** 튜닝 뒤 SGD · Momentum · AdaGrad · Adam 이 0.55%p 안에 모였고, SGD 는 학습률만 바꿔 +1.70%p 올랐다. | [§4.1](#41-옵티마이저보다-학습률) |
| F2 | **깊이보다 폭과 드롭아웃.** Adam 0.8904 → 0.9006 은 첫 층을 1024 로 넓혀서 얻었고, 드롭아웃 0.3 이 train − val 차이를 7.3%p → 4.7%p 로 줄였다. | [§4.2](#42-깊이보다-폭과-드롭아웃) |
| F3 | **배치 정규화는 '켜기만' 하면 역효과.** 같은 학습률에서 차이가 8.5%p 로 커졌고, BN 에 맞춰 학습률 · 드롭아웃을 다시 찾아도 약 0.90 에 머물렀다. | [§4.3](#43-배치-정규화는-이득이-없었다) |
| F4 | **seed 1개 1등은 사라진다.** 탐색 1등 0.9025 가 seed 3개로는 0.8957 이었고, BN 탐색 1등도 마찬가지였다. | [§4.4](#44-seed-1개-1등은-사라진다) |
| F5 | **짧은 탐색은 큰 학습률 쪽으로 치우친다.** 5 epoch 탐색 1등이 20 epoch 에서는 기준값보다 낮았다. | [§4.4](#44-seed-1개-1등은-사라진다) |
| F6 | **마지막 +0.58%p 는 새 기법이 아니라 인내에서 나왔다.** 기법은 그대로 두고 학습률을 절반으로, epoch 를 두 배로 늘렸다. | [§4.5](#45-학습률을-낮추고-더-오래) |
| F7 | **53 epoch 를 넘기면 외우기만 한다.** 400 epoch 까지 학습하면 train 은 0.999 가 되지만 val 은 0.906 근처에 머문다. | [§4.6](#46-400-epoch-까지-학습하면) |
| F8 | **10장짜리 시험은 거의 운이다.** 같은 모델이 epoch 에 따라 7~10장을 맞혔다. 평균 9.15장을 맞히는 모델이 0.7 을 받을 확률은 4% 였다. | [§4.7](#47-작은-시험은-운이-크다) |
| F9 | **MLP 의 한계는 셔츠.** 셔츠 정확도가 66.5% 이고 상의 4종이 오답의 대부분이라, 다음 단계는 CNN 이다. | [§4.8](#48-최종-모델이-틀리는-것) |
| F10 | **val 로 고른 모델이 처음 보는 데이터에서도 통했다.** 후보 9개의 val 과 test 순위 상관이 0.97 이었다. Competition 에서도 0.91 · 0.82 (어려운 세트에서 최고)가 나왔다. | [§5](#5-최종-모델과-competition) |

<p align="center"><img src="docs/assets/accuracy_journey.gif" width="760" alt="과제 기준값(0.8679)에서 최종 모델(0.9064)까지, 한 번에 하나씩 바꾼 val 정확도"></p>

---

## 목차
1. [문제와 규칙](#1-문제와-규칙)
2. [실험 규칙 (가져다 쓸 만한 부분)](#2-실험-규칙-가져다-쓸-만한-부분)
3. [버전 흐름 v1 → v4](#3-버전-흐름-v1--v4)
4. [발견](#4-발견)
5. [최종 모델과 Competition](#5-최종-모델과-competition)
6. [선행 연구와 비교](#6-선행-연구와-비교)
7. [배운 점 · 한계 · 다음 단계](#7-배운-점--한계--다음-단계)
8. [발표 자료](#8-발표-자료)
9. [재현](#9-재현)
10. [저장소 구조](#10-저장소-구조)
11. [참고 문헌](#11-참고-문헌) · [팀](#팀) · [저작권](#저작권)

---

## 1. 문제와 규칙

| 규칙 (팀플 안내문) | 작업에 준 영향 |
|---|---|
| 『밑바닥부터 시작하는 딥러닝』 4~6장 내용만 | 교재의 NumPy `MultiLayerNetExtend` + `Trainer` 를 쓴다. 기법은 SGD · Momentum · AdaGrad · Adam, Xavier · He, 배치 정규화, 가중치 감소, 드롭아웃, 검증 데이터 탐색. CNN(7장)은 쓰지 않음. |
| 6층 이하 | 은닉층 최대 5개 + 출력층. 학습 전에 코드가 확인한다. |
| 수동 탐색 후 **Randomized Search** | 모든 트랙이 수동 → 무작위 (2라운드) → 확인 순서. |
| 학습은 train/val 만, **test 는 성능평가 때만** | 48,000 / 12,000 분할. t10k 는 후보가 확정된 뒤에만 연다. |
| pickle 한 `MultiLayerNet(Extend)` 하나 제출. 채점은 `Neural_net/Competition` 에서 0~255 원본 픽셀로 | 0~1 로 학습했으므로 저장 직전에 스케일을 가중치에 넣는다 ([§2](#2-실험-규칙-가져다-쓸-만한-부분)). |

채점은 교수님 코드가 한다. `network_Team13.pkl` 을 불러 Fashion-MNIST t10k 에서 새로 뽑은 표본으로 `network.accuracy(x_test, t_test)` 를 계산한다.

## 2. 실험 규칙 (가져다 쓸 만한 부분)

```mermaid
flowchart LR
    A["기준값<br/>과제 4번 설정<br/>[100]×4, 20 ep, seed 3개"] --> B["수동 탐색<br/>학습률 5개, 10 ep"]
    B --> C["무작위 탐색<br/>lr=10^U(a,b), wd=10^U(c,d)<br/>30회 × 5 ep"]
    C --> D["2라운드<br/>상위 5개 범위로 좁혀<br/>30회 더"]
    D --> E["확인<br/>상위 2개 × seed 3개 × 20 ep"]
    E --> F["한 번에 하나씩<br/>구조 · 초깃값 · BN · 드롭아웃"]
    F --> G["확정<br/>train 48k, seed 0"]
    G --> H(["test t10k 1회<br/>+ pkl 저장"])
    style H fill:#fde8e0,stroke:#eb6834
    style E fill:#e3eefb,stroke:#2a78d6
```

| 항목 | 고정값 | 이유 |
|---|---|---|
| 데이터 분할 | train 48,000 / val 12,000, `SPLIT_SEED = 0`, 입력 0~1 | 교재와 같다. 모두가 같은 12,000장으로 비교한다. |
| seed | 확인은 항상 0 · 1 · 2, 평균 ± 표준편차로 보고 | 한 번 결과는 운이다 (F4). |
| 예산 | 무작위 탐색 30회 × 5 epoch, 트랙마다 최대 2라운드 | 옵티마이저끼리 같은 예산이라야 공정하다. |
| 공통 설정 | [`team_common.py`](v4/experiments/team_common.py), 팀장만 수정 | 누구의 숫자도 조건이 어긋나지 않게. |

**판정 기준.** val 평균으로 순위를 매긴다. 아래를 만족하면 1등과 *비슷함* 이다.

```text
1등 평균 − 후보 평균  <  max(0.5 %p, 1등 표준편차 + 후보 표준편차)
```

그보다 크면 *낮음* 이다. 비슷한 후보끼리는 seed 간 흔들림이나 train − val 차이가 작은 쪽을 고른다. 0.5%p 인 이유: 정확도 약 90% 에서 val 12,000장의 표본 오차만 √(0.9·0.1/12000) ≈ ±0.27%p 다.

**채점 코드가 읽을 수 있게 저장하기.** 모델은 x/255 로 학습했는데 채점은 원본 픽셀로 한다. (x/255)·W1 = x·(W1/255) 이므로 첫 층 가중치를 255 로 나누고, 변환 전후 예측이 같은지 assert 로 확인한다. 층마다 마지막 입력이 남아 있어서 pickle(protocol 4) 하기 전에 1장짜리 `predict` 로 비운다. 우리 pkl 은 22.6 MB 다 (교수님 예시 pkl 은 49 MB). 받은 pkl 은 화이트리스트 unpickler(`common.*`, `numpy.*`, `OrderedDict` 만 허용)로 연다.

## 3. 버전 흐름 v1 → v4

```mermaid
flowchart LR
    v1["<b>v1</b> · 11/25<br/>빠른 A/B 스크립트<br/>층 수, 옵티마이저<br/>(1,000장 평가)"] --> v2["<b>v2</b> · 11/25<br/>안내문 기준 설계<br/>단계별 계획 + lib<br/>(틀만, 실행 안 함)"]
    v2 --> v3["<b>v3</b> · 11/28–12/01<br/>옵티마이저 트랙 4개<br/>공통 규칙<br/>→ B6: val 0.9006"]
    v3 --> v4["<b>v4</b> · 12/02–12/08<br/>B6 재튜닝 · BN · 400 ep<br/>→ exp08: val 0.9064"]
    v4 --> c(["Competition 12/08<br/>13개 조 중 공동 1위"])
    style v4 fill:#e3eefb,stroke:#2a78d6
    style c fill:#fde8e0,stroke:#eb6834
```

| 버전 | 기간 | 무엇이었나 | 결과 | 문서 |
|---|---|---|---|---|
| **v1** | 11/25 | 파일 하나짜리 스크립트 (`baseline.py`, `compare.py`): SGD 기준값, 층 수 · 옵티마이저 A/B. 1,000장으로 정확도 측정, seed 42. | 즉석 비교 말고 공통 규칙이 필요하다는 걸 알게 됨. | [`v1/`](v1) |
| **v2** | 11/25 | 안내문 기준으로 다시 설계: 0 → 1a~1c (층 수 · 폭 · 활성화) → 2a~2d (옵티마이저 · 초깃값 · BN · 규제) → 3 수동 → 4 무작위 탐색 → final → check. '한 번에 하나씩, seed 3개, ±0.5%p' 규칙을 처음 만듦. | 다 돌리기 전에 v3 로 넘어감. 규칙은 이어짐. | [`v2/README.md`](v2/README.md) |
| **v3** | 11/28–12/01 | 팀원마다 트랙 하나. **SGD · Adam (김강우), Momentum (유민), AdaGrad (한민서)** 를 같은 `[100]×4` 기준값에서 비교한 뒤 구조 · 초깃값 · BN · 드롭아웃 실험. | **B6** = Adam [1024, 512, 256] + 드롭아웃 0.3: val 0.9006 ± 0.0008, test 0.8935. 중간발표. | [`v3/README.md`](v3/README.md) |
| **v4** | 12/02–12/08 | B6 재튜닝 (exp06 → 07 → 08, 한민서), BN 재탐색 (김강우), 다른 조 방법 적용 (유민), 400 epoch · 6만 장 확인. | **exp08**: val 0.9064 ± 0.0019, test 0.8983. 최종 발표 · Competition. | [`v4/README.md`](v4/README.md) |

## 4. 발견

> `v3/` · `v4/` 안의 그림은 한국어 라벨이다. 이 문서의 GIF 는 [`docs/make_readme_figures.py`](docs/make_readme_figures.py) 가 만든다 (영어 라벨).

### 4.1 옵티마이저보다 학습률

같은 신경망(`[100]×4`, He, ReLU, 배치 128, 20 epoch)에서 옵티마이저마다 같은 탐색 예산으로 튜닝했다.

| 옵티마이저 (담당) | 기준값 val | 튜닝 lr | 튜닝 wd | 튜닝 후 val (seed 3개) | 변화 |
|---|---|---|---|---|---|
| SGD (김강우) | 0.8679 | 0.01 → **0.115** | 3.49e-7 | 0.8849 ± 0.0043 | **+1.70%p** |
| Momentum (유민) | 0.8854 | 0.01 (유지) | 0 | 0.8854 ± 0.0030 | +0.00%p |
| AdaGrad (한민서) | 0.8867 | 0.0101 | 1.03e-6 | 0.8881 ± 0.0028 | +0.14%p |
| **Adam** (김강우) | 0.8885 | 7.83e-4 | 1.02e-6 | **0.8904 ± 0.0035** | +0.19%p |

- 1등과 4등의 차이가 **0.55%p** 라 판정 기준으로 넷 다 *비슷함* 이다.
- 교재 기본 학습률 0.01 은 SGD 에게 너무 작았다.
- Adam 을 고른 이유는 세 가지다: 평균이 가장 높고, 학습률에 둔감하고(0.0005~0.0022 가 모두 0.878~0.882), 구조를 넓힌 뒤에도 가장 높았다.
- 튜닝 전 기준값의 test 순위도 같았다 (SGD 0.8600 < Momentum 0.8770 < AdaGrad 0.8778 < Adam 0.8856, 선택이 끝난 뒤 기록).

![옵티마이저 비교](v3/results/report/report_1_optimizers.png)

### 4.2 깊이보다 폭과 드롭아웃

| 단계 (Adam, seed 3개) | 바꾼 것 | val |
|---|---|---|
| 튜닝 | `[100]×4`, lr 7.83e-4 | 0.8904 ± 0.0035 |
| 넓힘 | `[512, 256, 128, 64]` | 0.8924 ± 0.0044 |
| 탐색 3라운드 | lr 3.91e-4, wd 3.21e-5 | 0.8970 ± 0.0020 |
| 층 하나 줄임 | `[512, 256, 128]` | 0.8983 ± 0.0031 |
| **첫 층을 넓힘** | **`[1024, 512, 256]`** | **0.9006 ± 0.0018** (처음으로 seed 3개 평균 0.90 돌파) |
| + 드롭아웃 0.3 (B6) | 27 epoch | **0.9006 ± 0.0008**, 차이 7.3 → 4.7%p |

<details><summary>탈락한 시도 (일부러 남겨 둠)</summary>

| 시도 | val (seed 3개) | 탈락 이유 |
|---|---|---|
| 30 epoch, 드롭아웃 없음 | 0.8949 ± 0.0053 | 과적합 (train 0.963) |
| `[512, 512, 256, 128]` | 0.8959 ± 0.0055 | 깊다고 좋지 않음 |
| `[512, 256]` (은닉 2층) | 0.8963 ± 0.0003 | 너무 얕음 |
| 탐색 4라운드 | 0.8957 ± 0.0035 | 1등 0.9025 는 seed 1개의 운 (F4) |
| Xavier 초깃값 | 0.8967 ± 0.0002 | He 0.8983 (ReLU 에는 He, 예상대로) |
| SGD 40 epoch, lr 0.177 | 0.6296 ± 0.4598 | seed 0 이 24 epoch 뒤 발산 |
| 층 수 비교 (100개씩, 10 ep) | 6층 0.8818 < 5층 0.8844 | 일관되게 효과가 컸던 것은 폭 |

</details>

### 4.3 배치 정규화는 이득이 없었다

`[1024, 512, 256]`, Adam, seed 0, 20 epoch (v3), 하나씩 바꿨을 때:

| 조건 | val | train | 차이 |
|---|---|---|---|
| He (기준) | 0.9026 | 0.9635 | 6.1%p |
| + 배치 정규화 | 0.8917 | **0.9765** | **8.5%p** |
| + 드롭아웃 0.3 | 0.8988 | 0.9364 | 3.8%p |
| BN + 드롭아웃 0.3 | 0.8939 | 0.9477 | 5.4%p |

v4 에서는 BN 에게 공정한 기회를 주려고 BN 을 켠 채 따로 무작위 탐색을 했다 (lr = 10^U(−3.7, −2.5), 드롭아웃 = U(0.1, 0.5), 18회 × 20 epoch). 그 뒤 상위 2개를 seed 3개 × 53 epoch 로 확인했다.

| `[1024, 512, 128]`, wd 9.594e-6 | lr | 드롭아웃 | val (seed 3개) | 차이 |
|---|---|---|---|---|
| **exp08, BN 끔 (최종)** | 1.93e-4 | 0.30 | **0.9064 ± 0.0019** | 6.6%p |
| exp08 + BN | 1.93e-4 | 0.30 | 0.8999 ± 0.0014 | 8.2%p |
| BN + 탐색 1위 | 4.09e-4 | 0.25 | 0.8991 ± 0.0031 | 8.6%p |
| BN + 탐색 2위 | 8.80e-4 | 0.11 | 0.8984 ± 0.0023 | 8.7%p |

- 드롭아웃과 가중치 감소를 이미 쓰는 이 조합에서는 BN 이 train 만 더 잘 맞췄다.
- 큰 학습률이 좋을 거라는 예상도 틀렸다: lr 1.3e-3 이상은 대부분 하위권이었다.

### 4.4 seed 1개 1등은 사라진다

| 1등처럼 보였던 것 | seed 3개로 확인하니 |
|---|---|
| v3 Adam 탐색 4라운드: **0.9025** (seed 0) | 0.8957 ± 0.0035 |
| v4 BN 탐색 1위: 0.8992 vs exp08+BN 0.8911 (seed 0, 20 ep) | 0.8991 ± 0.0031 vs 0.8999 ± 0.0014 → *비슷함* |
| 5 epoch 탐색 1등 (Adam · Momentum) | 20 epoch 에서 기준값보다 낮음 (짧은 학습은 큰 학습률에 유리, Hyperband 와 같은 경고) |

그래서 모든 후보를 seed 3개 · 전체 길이의 *확인* 단계에 다시 넣었다.

### 4.5 학습률을 낮추고 더 오래

v4 는 v3 기법을 모두 그대로 두고 파라미터만 다시 맞췄다 (한민서, exp06 → 08).

| 단계 | 핵심 변화 | val (seed 3개) | test (기록만) |
|---|---|---|---|
| v3 B6 | `[1024, 512, 256]`, lr 3.91e-4, 27 ep | 0.9006 ± 0.0008 | 0.8935 |
| exp06 | `[1024, 512, 128]`, lr 3.95e-4, 32 ep | 0.9014 ± 0.0008 | 0.8924 |
| exp07 | lr 2.50e-4, 42 ep | 0.9042 ± 0.0018 | 0.8966 |
| **exp08** | **lr 1.93e-4, 53 ep** | **0.9064 ± 0.0019** | **0.8983** |

- 30 epoch 까지는 두 곡선이 겹친다.
- 학습률이 절반이라 그 뒤에도 val 이 천천히 올라 53 epoch 에 가장 높다. 대가로 차이가 4.7 → 6.6%p 로 커졌다.

![v3 B6 vs v4 exp08 학습 곡선](v4/results/report/report_v4_2_curves.png)

### 4.6 400 epoch 까지 학습하면

epoch 를 늘리면 무엇을 얻을까? exp08 설정 그대로 400 epoch 까지 학습했다 (seed 3개, CPU 로 약 5시간). 1 epoch 는 가중치를 375번 고치는 것이다.

<p align="center"><img src="docs/assets/train_vs_val_400.gif" width="760" alt="400 epoch 동안 train 은 0.999 까지 오르고 val 은 0.906 근처에 머문다"></p>

| epoch | train | val (seed 3개) | 차이 |
|---|---|---|---|
| 10 | 0.9060 | 0.8866 | 1.9%p |
| **53 (제출 모델)** | 0.9720 | 0.9064 | 6.6%p |
| 100 | 0.9890 | 0.9068 | 8.2%p |
| 400 | 0.9990 | 0.9070 | 9.2%p |

- 10 epoch 구간 평균으로 가장 높은 곳(337~346 epoch)은 0.9078 로, 53 epoch 근처보다 +0.4%p 다. 판정 기준으로 *비슷함* 이고, 계산은 6~7배가 든다.
- 6만 장 전부(train + val)로 53 epoch 도 학습해 봤다. test 0.9006 vs 0.8983 으로 표본 오차(±0.3%p) 안이었다. 과적합을 확인할 val 이 남지 않아 채택하지 않았다.

### 4.7 작은 시험은 운이 크다

교수님 예시 파일은 **10장**뿐이었다.

- 중간발표 모델 B6 는 여기서 0.7 을 받았다. 버그가 아니라 가장 약한 클래스(티셔츠 2장, 코트 1장)를 틀린 것이었다.
- B6 의 클래스별 test 정확도로 계산하면 기대 점수는 9.15/10, 7장 이하 확률은 약 4% 다.
- 10장 점수가 얼마나 흔들리는지 보려고 400 epoch 학습을 다시 돌려 **체크포인트 1,200개 전부**를 채점했다. seed 0 · 53 epoch 체크포인트는 제출 pkl 과 같은 모델이다 (가중치 최대 차이 5e-14).

| 체크포인트 | 10/10 | 9/10 | 8/10 | 7/10 | 6/10 |
|---|---|---|---|---|---|
| 1,200개 (seed 3개 × 400 epoch) | 8% | 54% | 31% | 6% | 1% |

- 53 epoch 이후 평균은 8.6~8.8/10 에서 오르지 않는다. 바로 옆 epoch 끼리도 7~10 을 오간다.
- 8번(티셔츠를 셔츠로 봄)은 체크포인트 85% 가 틀렸다.
- **10장 점수로 epoch 를 고르면 안 된다.**

![교수님 10장 epoch 별](v4/results/kangwoo/kangwoo_long_exp08_prof10.png)

### 4.8 최종 모델이 틀리는 것

t10k 에서 측정했다 (모델 확정 뒤 1회).

- **잘 맞힘 (96% 이상):** 바지, 가방, 스니커즈, 샌들, 앵클부츠.
- **약함:** 드레스 88.3, 코트 86.4, 티셔츠 86.1, 풀오버 84.9, **셔츠 66.5%** (오답 1,017장 중 335장).
- **가장 많이 헷갈린 쌍:** 셔츠 → 티셔츠 117, 티셔츠 → 셔츠 100, 셔츠 → 풀오버 98, 셔츠 → 코트 96.
- MLP 는 28×28 픽셀을 한 줄로 펴서 보기 때문에 칼라 · 단추 · 소매 차이가 몇 픽셀뿐이다. 위치 · 모양을 보는 CNN(7장)이 다음 단계지만 과제 범위 밖이었다.

![클래스별 정확도와 혼동 행렬](v4/results/report/report_v4_3_errors.png)
![가장 많이 헷갈린 쌍](v4/results/report/report_v4_4_error_examples.png)

## 5. 최종 모델과 Competition

```python
# v4/experiments/minseoHan/final_save_minseo.py — 제출한 network_Team13.pkl (22.57 MB)
final_cfg = {
    "hidden_size_list": [1024, 512, 128],   # Affine 4층 (6층 이하)
    "activation": "relu",
    "weight_init_std": "he",
    "use_batchnorm": False,
    "use_dropout": True,  "dropout_ratio": 0.3014,
    "weight_decay_lambda": 9.594154960468419e-06,
    "optimizer": "adam",
    "optimizer_param": {"lr": 0.0001927194678927587, "beta1": 0.9, "beta2": 0.999},
    "mini_batch_size": 128,
    "epochs": 53,
    "seed": 0,                               # 확인은 seed 0, 1, 2
}
```

| | v3 B6 (중간발표) | **v4 exp08 (최종)** |
|---|---|---|
| val (12,000장, seed 3개) | 0.9006 ± 0.0008 | **0.9064 ± 0.0019** |
| train − val | 4.7%p | 6.6%p |
| test t10k (10,000장, 1회) | 0.8935 | **0.8983** |
| 교수님 예시 10장 | 0.7 | 0.9 |
| **Competition** (처음 보는 표본, 13개 조) | — | **data1 0.91** (13개 조 중앙값 0.91) · **data2 0.82** (최고, 공동) |
| **최종 점수** | — | 발표 14.5 + Competition 5/5 = **19.5, 13개 조 중 공동 1위** |

모든 조가 data2 에서 더 낮았다 (0.65~0.82). 어려운 세트였고, 그 세트에서 val 로 고른 우리 모델이 가장 잘 버텼다.

## 6. 선행 연구와 비교

| 논문 | 주장 | 우리 결과 | 판정 |
|---|---|---|---|
| Xiao et al. 2017 (Fashion-MNIST) | sklearn MLPClassifier 최고 test 0.871, 표 최고 SVC 0.897 | NumPy MLP test 0.8983 | **원 논문 MLP 보다 +2.7%p**, 표 최고 SVC 보다 높음 |
| Choi et al. 2019 | 옵티마이저 순위는 튜닝 방법이 좌우 | 튜닝 뒤 4개 차이 0.55%p | 일치 |
| Wilson et al. 2017 | 적응형 방법은 빨리 배우고 일반화가 나쁠 수 있다 | Adam 이 가장 빨리 오르고 12 epoch 에 멈췄지만 SGD 보다 낮지는 않았다 | 부분 일치 |
| Ioffe & Szegedy 2015 (BN) | 큰 학습률 가능, 규제 효과 | 드롭아웃 · 가중치 감소가 있으면 이득 없음, 차이만 커짐 | 부분 일치 / 불일치 |
| Li et al. 2019 (Dropout × BN) | 함께 쓰면 variance shift | BN + 드롭아웃 < 드롭아웃만 | 일치 |
| Srivastava et al. 2014 (Dropout) | 과적합 감소 | 차이 7.3 → 4.7%p | 일치 |
| He et al. 2015 / Glorot & Bengio 2010 | ReLU 에는 He 초깃값 | He 0.8983 > Xavier 0.8967 | 일치 (차이 작음) |
| Bergstra & Bengio 2012 | 무작위 탐색, 중요한 하이퍼파라미터는 소수 | 학습률이 결과를 좌우, 가중치 감소는 범위 안에서 영향 적음 | 일치 |
| Li et al. 2018 (Hyperband) | 짧은 학습 순위 ≠ 긴 학습 순위 | 5 epoch 1등이 20 epoch 에서 밀림 | 일치 |
| Keskar et al. 2017 | 큰 배치는 일반화가 나쁘다 | 10 epoch 에서 배치 256 이 가장 낮음, 20 epoch 에서는 32 = 128 | 부분 일치 |

## 7. 배운 점 · 한계 · 다음 단계

**배운 점**
1. **비교하기 전에 조건부터 맞춘다.** 분할 · 구조 · 예산 · seed 를 공통 모듈 하나로 고정한다.
2. **한 번 결과는 일화다.** 전체 길이로 seed 3개 이상 확인한다.
3. **기법 쇼핑보다 하이퍼파라미터.** 옵티마이저 차이는 0.55%p 였고, 학습률(+1.70%p) · 폭과 드롭아웃(+1.0%p) · 인내(+0.58%p)가 더 컸다.
4. **실패한 실험도 남긴다.** 6층의 하락, BN 의 역효과, SGD 발산이 모두 결정의 근거가 됐다.
5. **작은 평가는 흔들린다.** 10장이면 1장 = 10%p, 200장이어도 ±2.1%p 다.

**한계 · 다음 단계**
- 셔츠 66.5% 는 위치 · 모양 정보가 필요하다: CNN (이번 범위 밖).
- 6.6%p 과적합: 53 epoch 에 맞춰 드롭아웃 · 가중치 감소를 다시 찾으면 줄일 수 있다.
- seed 5개 이상, 다른 분할 seed 로 교차 확인. B6 vs exp08 를 최고 epoch 끼리 비교하면 +0.48%p 로 기준선 근처다.
- 모든 시도의 수치 기록 (v4 의 다른 조 방법 적용은 수치를 남기지 못함).

## 8. 발표 자료

| 자료 | 날짜 | 내용 |
|---|---|---|
| [중간발표 (v3) — PDF, 13장](docs/slides/v3_midterm_2026-12-01.pdf) | 2026-12-01 | 실험 규칙, 옵티마이저 비교, 구조 · BN · 드롭아웃, B6, 논문 비교 |
| [최종 발표 (v4) — PDF, 13장](docs/slides/v4_final_2026-12-08.pdf) | 2026-12-08 | B6 가 0.7 인 이유, exp06→08, BN 재탐색, 다른 조 방법, 오답 분석 |

## 9. 재현

Python 3.8 + NumPy + matplotlib (GIF 는 Pillow)이면 된다. GPU · 다운로드 필요 없음: Fashion-MNIST 는 `v*/data/fashion/` 에 들어 있다.

```bash
cd v4/experiments/minseoHan
python final_save_minseo.py               # 최종 모델: train 48k → test 1회 → ../../Competition/network_Team13_minseo.pkl
```

```bash
cd v4/experiments/kangwoo
python long_epochs_exp08.py 0 quick       # 코드 확인 (1,000장, 2 epoch). quick 을 빼면 400 epoch 실험
```

```bash
cd v3/experiments
python s2_compare.py                      # v3 옵티마이저 4개 비교표 (저장된 csv 로)
```

```bash
python docs/make_readme_figures.py        # 이 문서의 GIF 를 csv 로 다시 만듦
```

```bash
cd v4/Competition
python check_Team13.py                    # 교수님 방식으로 pkl 채점 (test_data.pkl 필요, git 에 없음)
```

seed 는 실행마다 고정이라 다시 돌리면 같은 모델이 나온다: seed 0 · 53 epoch 체크포인트가 제출 pkl 과 5e-14 까지 같았다. 스레드 수를 바꿔도 결과는 같았다.

## 10. 저장소 구조

```text
.
├── README.md · README.ko.md    이 문서 (영어 · 한국어)
├── docs/
│   ├── slides/                 중간 · 최종 발표 자료 (PDF)
│   ├── assets/                 README GIF
│   └── make_readme_figures.py
├── v4/                         최종 (12/02–12/08) — 교수님 PC 의 Neural_net/ 과 같은 구조
│   ├── README.md               v4 상세 보고서
│   ├── 개발일지.md              실험 기록: 모든 실행, 모든 숫자
│   ├── common/ · data/         교재 코드 (수정 없음) · Fashion-MNIST
│   ├── experiments/            team_common.py · minseoHan/ (exp06–08, final_save) · kangwoo/ (BN, 400 epoch)
│   ├── results/                트랙별 csv + png
│   └── Competition/            check_Team13.py (채점 방식 재현)
├── v3/                         중간발표 (11/28–12/01) — 같은 구조, 옵티마이저 트랙 4개, 상세 보고서
├── v2/ · v1/                   초기 설계 (11/25)
├── 협업가이드.md                 팀 Git 작업 방법
└── LICENSE
```

일부러 git 에 넣지 않은 것: `*.pkl` (모델, 교수님 예시 데이터) 와 교수님 채점 코드 (연락처 포함).

## 11. 참고 문헌

- Xiao, Rasul, Vollgraf (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747) · [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
- Choi et al. (2019). *On Empirical Comparisons of Optimizers for Deep Learning.* [arXiv:1910.05446](https://arxiv.org/abs/1910.05446)
- Wilson et al. (2017). *The Marginal Value of Adaptive Gradient Methods in Machine Learning.* [arXiv:1705.08292](https://arxiv.org/abs/1705.08292)
- Kingma & Ba (2015). *Adam.* [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) · Duchi, Hazan, Singer (2011). *AdaGrad.* JMLR 12
- He et al. (2015). *Delving Deep into Rectifiers.* [arXiv:1502.01852](https://arxiv.org/abs/1502.01852) · Glorot & Bengio (2010). AISTATS
- Ioffe & Szegedy (2015). *Batch Normalization.* [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
- Srivastava et al. (2014). *Dropout.* JMLR 15 · Li et al. (2019). *Disharmony between Dropout and Batch Normalization.* [arXiv:1801.05134](https://arxiv.org/abs/1801.05134)
- Bergstra & Bengio (2012). *Random Search for Hyper-Parameter Optimization.* JMLR 13 · Li et al. (2018). *Hyperband.* [arXiv:1603.06560](https://arxiv.org/abs/1603.06560)
- Keskar et al. (2017). *On Large-Batch Training for Deep Learning.* [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
- 교재 코드: [WegraLee/deep-learning-from-scratch](https://github.com/WegraLee/deep-learning-from-scratch) (`common/`, `ch06/`)

## 팀

| | 역할 |
|---|---|
| **김강우** (팀장) | 공통 실험 코드, SGD · Adam 트랙, 구조 · 규제 실험, BN 재탐색, 400 epoch 분석, 보고서 |
| **유민** | Momentum 트랙, 배치 정규화 비교, 다른 조 방법 검토 |
| **한민서** | AdaGrad 트랙, 0~5단계 실험, v4 재튜닝 (exp06–08 → 최종 모델), pkl 경량화 |

## 저작권

© 2026 신경망 13조 (김강우, 유민, 한민서). All rights reserved. 이 저장소의 실험 코드 · 결과 · 문서는 허락 없이 복제 · 수정 · 배포하거나 다른 과제 · 대회 제출물에 쓸 수 없습니다. 교재 코드(`common/`, `ch06/`)와 Fashion-MNIST 데이터는 각 원저작자의 MIT 라이선스를 따릅니다. 자세한 내용은 [LICENSE](LICENSE) 참고.
