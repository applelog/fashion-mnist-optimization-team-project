# v2 — 안내문(PDF) 기준 실험 설계

> **이 폴더의 모든 것은 `팀플안내(신경망)-2026.11.04.pdf` 를 기준으로 만든다. 안내문이 곧 평가 기준이다.**
> v1(저장소 루트의 기존 md·`Neural_Net/experiments/*.py`)은 그대로 두고 참고만 한다.

```text
v2/
├── experiments.py   ← 팀원이 고치는 파일: 기준 설정 · 단계별 실험 설정 · 최종 설정 (전부 맨 위에)
├── lib.py           ← 고치지 않는 파일: 학습 · 기록 · 비교분석 · pkl 저장/확인
├── results/         ← 실행하면 자동 생성 (csv · 표 · 그래프)
├── README.md
└── 할일.md
```

---

## 1. 안내문 요구사항 ↔ 우리가 하는 것 ↔ 증거

| 안내문 | 우리가 하는 것 | 증거(발표·제출) |
|---|---|---|
| Fashion-MNIST, `mnist_reader` 로 load | `lib.load_train_val()` 이 `mnist_reader.load_mnist` 사용 | 코드 |
| **교재 4, 5, 6장 내용만 활용** | 모델 `common/MultiLayerNetExtend`, 학습 `common/Trainer` 만 사용. 기법도 6장 범위만 | 코드, 4절 표 |
| **6층 이하 신경망** | 은닉층 최대 5개 → Affine 6층. 넘으면 학습 전에 에러 | 코드, `check` 출력 |
| 팀별 최선의 모델 **하나** 결정·제안 | 단계마다 결론을 `BASE` 에 누적 → 최종 BASE 로 `final` | `progress.md`, `final.json` |
| **여러 비교 실험으로 합리성 증명** | 단계마다 '한 가지만 바꾼' 비교, seed 3개 평균 ± 표준편차, 공통 판정 규칙 | `results/<단계>_summary.md`, 그래프 |
| 효과적인 결과 정리 | `analyze` 가 단계별 표·곡선·막대, 전체 향상 그래프 자동 생성 | `results/*.png`, `progress.png` |
| **모델(구조) 결정 실험 필요** | 1a 층 수, 1b 뉴런 수, 1c 활성화 함수 | `1a~1c_summary.md` |
| **수동 탐색 후 Randomized Search 필수** | 3 수동 탐색(범위 감 잡기) → 4 Randomized Search (60회, 범위 좁혀 반복) | `3_*`, `4_*_scatter.png` |
| **학습·검증 데이터만 사용, test 는 성능평가 때만** | train 60,000 → 48,000 / 12,000(val). test 는 `final` 에서 **한 번만** | `lib.load_test` 호출 위치 |
| Competition: `Neural_net\Competition` 에서 실행 | pkl 을 `Neural_Net/Competition/` 에 저장, `check` 로 교수님 PC 조건 재현 | `check` 출력 |
| pkl = MultiLayerNet / MultiLayerNetExtend 객체 | `MultiLayerNetExtend` 객체를 pickle | `check` 출력 |
| 제출: `network_TeamN.pkl` | `experiments.py` 의 `FINAL["TEAM_NO"]` | 파일 |
| **코드 주석 필수** | v2 코드는 전부 주석 포함 | 코드 |
| PPT(다소 자세히 + 팀원 소감), **팀원 전원 발표** | 단계별 summary·그래프를 슬라이드에 그대로 사용 (6절) | PPT |

---

## 2. 실험 흐름

```mermaid
flowchart LR
    S0["0 베이스라인<br/>(고정 기준)"] --> S1["1 구조 결정<br/>1a 층 수 · 1b 뉴런 수 · 1c 활성화"]
    S1 --> S2["2 학습 기법<br/>2a 옵티마이저 · 2b 초깃값<br/>2c 배치정규화 · 2d 가중치감소/드롭아웃"]
    S2 --> S3["3 수동 탐색<br/>학습률 · 배치 크기"]
    S3 --> S4["4 Randomized Search<br/>60회 → 범위 좁혀 반복"]
    S4 --> S5["final<br/>test 1회 · pkl 저장"]
    S5 --> S6["check<br/>Competition 확인"]
```

**단계마다 결론을 BASE 에 쌓는다.** 한 단계가 끝나면 → `analyze` 로 판정 → 팀장이 `experiments.py` 의 '결정 기록'에 한 줄 추가 → 다음 단계는 새 BASE 에서 시작.

---

## 3. 비교 분석 방법 (모든 단계 공통)

### 3-1. 실험 원칙 — "차이의 원인을 하나로 말할 수 있게"
| 원칙 | 방법 | 이유 |
|---|---|---|
| 한 번에 하나만 바꾸기 | 후보 = BASE + 바꾼 값 (`candidates`) | 좋아진 이유를 그 값으로 설명 가능 |
| 같은 데이터 | val 12,000장 고정 (`SPLIT_SEED=42`) | 팀원끼리 결과 비교 가능 |
| 같은 학습 예산 | 비교 단계는 epoch 10 (2d 만 20) | 오래 학습한 쪽이 유리해지는 것 방지 |
| 운 제거 | seed 3개(0,1,2) 평균 ± 표준편차 | 한 번 결과는 우연일 수 있음 |
| 공정한 옵티마이저 비교 | 옵티마이저마다 학습률 3개, 각자 최고끼리 비교 | 학습률 하나로 비교하면 불공정 |
| test 는 끝까지 안 봄 | 판단은 전부 val 로 | 안내문 (중요!) |

### 3-2. 지표와 판정 규칙 (`analyze` 가 자동 판정)
| 순위 | 지표 | 좋은 것 |
|---|---|---|
| 1 | **val 정확도 평균** | 높을수록 |
| 2 | **gap = train − val** | 작을수록 (0.05 이상이면 오버피팅) |
| 3 | 학습 시간 | 짧을수록 |

- **비슷함**: 최고 후보와 차이가 **0.5%p 미만** 또는 **두 후보 표준편차 합 이하** → 오차 범위. 이때는 더 단순하거나 빠른 쪽을 고르고 그 이유를 적는다. (Competition 200장에서 1장 = 0.5%p)
- 학습 곡선으로 상태 진단: 계속 오름 → epoch 부족 / val 정체·train 만 오름 → 오버피팅 / 0.1 근처 평평 → 학습 실패 / 들쭉날쭉 → 학습률 과대

### 3-3. 산출물 (자동 생성, `v2/results/`)
| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `<단계>.csv` | 모든 실행 기록 (설정·정확도·곡선) | 원자료 |
| `<단계>_summary.md` | 순위 표 + 판정 + 결론 칸 | 개발일지, PPT 표 |
| `<단계>_curves.png` | 후보별 학습 곡선 | PPT |
| `<단계>_bar.png` | 평균 ± 표준편차 막대 | PPT |
| `4_random_search_r*_scatter.png` | 탐색 값 vs val (좋은 범위) | PPT, 다음 라운드 범위 |
| `progress.md / .png` | 단계별 최고 val, 베이스라인 대비 +%p | PPT 결론 슬라이드 |
| `final.json` | 최종 설정과 train/val/test | PPT, 보고서 |

### 3-4. 결론 쓰는 형식 (summary.md 의 '결론' 칸, 개발일지)
> "BASE 에서 **무엇을** 바꿨더니 val **a → b (+c %p, ±표준편차)**, gap **d → e**. 그래서 **이것을 선택**."
> 예) "SGD→Adam(lr 0.001): val 0.867 → 0.885 (+1.8%p ±0.2), gap 차이 없음 → Adam 선택"

---

## 4. 사용하는 교재 기법 (4·5·6장 범위 확인)

| 기법 | 교재 | 설정 이름 |
|---|---|---|
| 미니배치 학습, 손실함수(교차 엔트로피) | 4장 | `BATCH_SIZE` |
| 오차역전파, Affine/ReLU/Sigmoid/Softmax 계층 | 5장 | `ACTIVATION` |
| SGD · Momentum · AdaGrad · Adam | 6.1 | `OPTIMIZER`, `LR` |
| 가중치 초깃값 (std / Xavier / He) | 6.2 | `WEIGHT_INIT` |
| 배치 정규화 | 6.3 | `USE_BATCHNORM` |
| 가중치 감소 · 드롭아웃 | 6.4 | `WEIGHT_DECAY`, `USE_DROPOUT`, `DROPOUT_RATIO` |
| 검증 데이터, 하이퍼파라미터 최적화(랜덤 탐색) | 6.5 | train/val 분할, `4_random_search_r*` |

---

## 5. 실행 방법

저장소 루트에서 (예: `cd fashion-mnist-optimization-team-project`)

```bash
python v2/experiments.py list
```

```bash
python v2/experiments.py 1a_depth
```

```bash
python v2/experiments.py analyze 1a_depth
```

| 명령 | 하는 일 |
|---|---|
| `python v2/experiments.py <단계>` | 그 단계 학습 → `results/<단계>.csv` (다시 돌리면 덮어씀) |
| `python v2/experiments.py analyze <단계>` | 순위 표 · 곡선 · 막대 (Randomized Search 는 산점도 추가) |
| `python v2/experiments.py analyze all` | 단계별 향상 표·그래프 (`progress.md/.png`) |
| `python v2/experiments.py final` | 최종 학습 → test 1회 → `Neural_Net/Competition/network_TeamN.pkl` |
| `python v2/experiments.py check` | 교수님 PC 조건으로 pkl 열기 · test_data.pkl 형식 확인 |

- 실험 내용을 바꾸려면 `experiments.py` 의 **`STAGES` 에서 자기 단계 블록만** 고친다 (`seeds`, `epochs`, `candidates`).
- Randomized Search 2라운드: `"4_random_search_r1"` 블록을 복사해 `"4_random_search_r2"` 로 이름 바꾸고 `space` 범위만 좁힌다 (1라운드 설정은 기록으로 남김).
- 시간(맥 기준 대략): 후보 1개 × seed 1개 × 10 epoch ≈ 30초 (`[100]*4`). 1a ≈ 8분, 2a(12후보) ≈ 18분, 4(60회×5epoch) ≈ 15분. 큰 모델일수록 더 걸림.

| `experiments.py` 안의 블록 | 담당 |
|---|---|
| `BASELINE`, `BASE` + 결정 기록 | 팀장 |
| `0_baseline` | 팀장 |
| `1a_depth` `1b_width` `1c_activation` | A |
| `2a_optimizer` `2b_init` `2c_batchnorm` `2d_regularization` | B |
| `3_manual_search` `4_random_search_r*` | C |
| `FINAL` | 팀장 + B |

> 세 명이 같은 파일을 고치므로 **자기 블록만** 고친다. 다른 줄이면 Git 이 자동으로 합친다. 충돌이 나면 [협업가이드](../협업가이드.md)의 충돌 해결 참고.

할 일 체크리스트: 👉 [할일.md](할일.md)

---

## 6. 발표(PPT) 구성 — 산출물을 그대로 배치

1. 문제와 규칙 (안내문 요약: Fashion-MNIST, 4·5·6장, 6층 이하, test 사용 규칙)
2. 실험 설계 (2절 흐름도 + 3-1 원칙 표) ← "합리성"의 근거
3. 베이스라인 (`0_baseline`)
4. 구조 결정 (1a·1b·1c: 막대 + 결론 한 줄) — **A 발표**
5. 학습 기법 (2a~2d: 곡선 + 막대 + 결론) — **B 발표**
6. 하이퍼파라미터 (3 수동 → 4 Randomized Search 산점도·범위 좁히기) — **C 발표**
7. 최종 모델과 성능 (`progress.png`, test 정확도) — **팀장 발표**
8. 팀원 소감 (안내문: 맨 뒤 첨부)

---

## 7. 제출 (Competition)

- 제출은 **`network_TeamN.pkl` 하나**. 교수님 PC 의 `Neural_net\Competition` 폴더에서 교수님 코드가 열어 200장 accuracy 를 잰다.
- pkl 에는 숫자(가중치)와 클래스 이름만 들어간다 → 교수님 PC 의 원본 `common/` 으로 열림. **`common/` 은 절대 수정하지 않는다.**
- 전처리 코드는 보낼 수 없다 → 학습 입력 형식(`lib.NORMALIZE`)이 `test_data.pkl` 과 같아야 한다. `check` 가 확인.
- 제출 방법은 안내문 2쪽(이메일)과 부록(15주 게시판)이 다름 → 교수님께 확인.
