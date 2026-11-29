# 실험 폴더 — 13조 실험 설계

> 실험 결과 · 분석 · 결론은 저장소 맨 앞 [README.md (최종 보고서)](../../README.md) 에 있습니다. 이 문서는 실험 코드의 설계와 사용법입니다.

> 안내문 목표: **여러 비교 실험을 통해 제안하는 방법의 합리성을 증명**한다.
> 조건: 교재 4·5·6장 기법만 · 6층 이하 · 학습/판단은 train·val 로만 (test 는 최종 평가 1회) · 수동 탐색 후 Randomized Search 필수

## 1. 실험 순서 (수업 슬라이드 "팀플: 학습관련 기술들" 순서)

| 단계 | 파일 | 담당 | 무엇을 보이나 |
|---|---|---|---|
| 모델 결정 | `s1_structure.py` (`depth` → `width`) | 팀장 | 층 수(2~6층)·뉴런 수 → 4개 옵티마이저 **평균** val 이 가장 높은 구조 |
| ① 옵티마이저 | `s2_sgd.py` · `s2_momentum.py` · `s2_adagrad.py` · `s2_adam.py` | 팀장 2개 · 팀원 2명 1개씩 | 각 옵티마이저의 **최선** (수동 탐색 → 무작위 탐색 → seed 3개 확인) |
| ① 비교 | `s2_compare.py` | 팀장 | **각자 최선끼리** 같은 조건으로 비교 → 제안 옵티마이저 |
| ②③④ | `s3_regularization.py` | 팀장 | 초깃값(He / Xavier) · 배치 정규화 · 드롭아웃 (교재 `MultiLayerNetExtend` 옵션만) |
| 최종 | `final_save.py` | 팀장 | 최선의 모델 1개 → test 1회 → `../Competition/network_Team13.pkl` |
| 보고서 그림 | `report_figures.py` | 팀장 | 저장된 결과 csv 로 최종 보고서 그림 9장 (`../results/report/`) |
| 별도 트랙 | `minseoHan/exp00~05` | 한민서 | 자체 조건 0~5단계 (구조 → 옵티마이저 → 초깃값 → BN → 정규화 → 무작위 탐색 → 최종) |

```mermaid
flowchart LR
    S1["모델 결정<br/>s1_structure"] --> T1["SGD 트랙"] & T2["Momentum 트랙"] & T3["AdaGrad 트랙"] & T4["Adam 트랙"]
    T1 & T2 & T3 & T4 --> C["s2_compare<br/>각자 최선끼리 비교"]
    C --> N["②③④<br/>초깃값 · BN · 정규화"] --> F["final_save<br/>test 1회 → pkl"]
```

## 2. 공정한 비교 규칙 — `team_common.py` (팀장만 수정)

| 규칙 | 값 | 이유 |
|---|---|---|
| 같은 데이터 분할 | `SPLIT_SEED = 0`, train 48,000 / val 12,000 | 누가 돌려도 같은 문제를 푼다 |
| 같은 구조·초깃값·배치 | `HIDDEN`, He, ReLU, 배치 128 | 옵티마이저 말고는 같게 (한 번에 하나만 바꿈) |
| 같은 탐색 예산 | 수동 10 epoch · 무작위 30회 × 5 epoch (최대 2라운드) · 확인 seed 3개 × 20 epoch | "더 오래 찾은 사람이 이김"을 막음 |
| 같은 판단 기준 | 학습 직후 **val 12,000장 전체** 정확도 | Competition 점수(accuracy)와 같은 단위, test 는 안 씀 |
| seed 3개 평균 ± 표준편차 | `SEEDS = [0, 1, 2]` | 한 번의 우연으로 결론 내지 않음 |

**판정 (`s2_compare.py`)**: ★ 최고 / **비슷함** (차이 < max(0.5%p, 두 표준편차의 합)) / 낮음.
'비슷함'이면 더 빠르거나 gap(train − val)이 작은 쪽을 근거와 함께 고를 수 있다.

## 3. 트랙 담당자 할 일

팀은 **팀장 포함 3명**: 팀장이 트랙 2개, 나머지 팀원 2명이 1개씩 맡는다.

| 트랙 | 파일 | 담당 |
|---|---|---|
| SGD | `s2_sgd.py` | 강우 |
| Momentum | `s2_momentum.py` | 유민 |
| AdaGrad | `s2_adagrad.py` | 한민서 |
| Adam | `s2_adam.py` | 강우 |

```bash
# 0) 브랜치 만들기 (test 에서 시작)
git switch test
git pull
git switch -c exp/이름-옵티마이저        # 예: exp/minji-adam
cd v3/experiments
```

1. **(처음 한 번) 코드 확인**: 파일 맨 위 `QUICK = True` → `python s2_adam.py` (몇 초) → 에러 없으면 `QUICK = False` 로 되돌림
2. **수동 탐색**: `STEP = 'manual'` → 실행 → 출력의 "가장 좋은 학습률" 주변으로 `LR_RANGE` 를 정함
3. **무작위 탐색**: `STEP = 'random'`, `ROUND = 1` → 실행 → 출력된 **"상위 5개 범위"** 로 `LR_RANGE`·`WD_RANGE` 를 좁히고 `ROUND = 2` 로 한 번 더
4. **확인**: 출력된 최고값을 `BEST_LR`, `BEST_WD` 에 적고 `STEP = 'confirm'` → `val acc 0.xxxx ± 0.xxxx`
5. **PR**: 자기 트랙 파일 + `../results/<옵티마이저>/` 만 커밋 → push → PR (**base: `test`**) → 본문에 4)의 결과 줄과 "범위를 왜 그렇게 좁혔는지" 적기

- AI·논문으로 범위의 시작값을 정해도 된다. 대신 **출처(논문 이름·수치)를 PR 에 적고**, 최종 근거는 우리 val 실험 결과(csv·그래프)로 한다.
- 고유 값(`OPTIMIZER_PARAM`: Momentum 의 `momentum`, Adam 의 `beta1`·`beta2`)은 교재 기본값으로 시작. 바꿨다면 PR 에 근거를 적는다.

**하면 안 되는 것**: `team_common.py`·`common/` 수정 · test(t10k) 사용 · 다른 트랙 파일 수정 · 남의 결과 파일 덮어쓰기

## 4. 결과 파일 (`v3/results/` — 트랙별 폴더)

`team_common.save_csv` 가 **파일 이름의 첫 단어로 폴더를 정한다** (예: `sgd_confirm.csv` → `results/sgd/`, `final.csv` → `results/final/`).

| 폴더 | 들어 있는 것 | 만드는 곳 · 담당 |
|---|---|---|
| `sgd/` · `momentum/` · `adagrad/` · `adam/` | `<옵티마이저>_baseline`(교재 기본 학습률, 과제 4번 설정) · `_manual` · `_random_r<N>` (`_top20.png`, `_scatter.png`) · `_confirm` | s2 트랙 (SGD·Adam 강우, Momentum 유민, AdaGrad 한민서) |
| `sgd/sgd_wide_*` · `adam/adam_wide_*` | 넓은 구조에서 다시 한 탐색·확인 (구조 개선 단계) | s2_sgd · s2_adam (강우) |
| `adam/adam_wide_reg_*` | ②③④ 초깃값 · 배치 정규화 · 드롭아웃 비교 | s3_regularization (강우) |
| `structure/` | 층 수 · 뉴런 수 × 옵티마이저 | s1_structure (강우) |
| `batch/` | 배치 크기 32 · 64 · 256 (배치 크기만 바꿔 confirm) | s2_sgd (강우) |
| `minseoHan/` | 한민서 0~5단계 (구조 → 옵티마이저 → 초깃값 → BN → 정규화 → 무작위 탐색 → 최종) | `minseoHan/exp*.py` (한민서) |
| `compare/` | 4개 옵티마이저 비교 표 · 그래프 (기준값 vs 각자 최선) | s2_compare (팀장) |
| `final/` | 최종 모델 `final.csv/png` + 테스트 평가 후보 9개 `final_candidates.csv` | final_save (팀장) |
| `report/` | 최종 보고서(README) 그림 | report_figures (팀장) |

csv 열: `optimizer, step, round, lr, weight_decay, optimizer_param, hidden, seed, epochs, train_acc, val_acc, gap, sec, val_curve, train_curve`
(`quick_*` 파일은 코드 확인용이라 git 에 올라가지 않는다)

## 5. 교재 코드와의 대응

| 우리 파일 | 따라 한 교재 코드 (ch06) |
|---|---|
| `team_common.load_train_val` | `hyperparameter_optimization.py` 의 검증 데이터 분할 (`shuffle_dataset` + 20%) |
| `s2_*.py` 의 `__train`, 무작위 탐색 루프 | `hyperparameter_optimization.py` (`10 ** np.random.uniform(a, b)`) |
| `s1_structure.py` | `optimizer_compare_mnist.py` (4개 옵티마이저) + `Trainer` |
| 그래프 (실선 val · 점선 train, 상위 20개 격자) | `overfit_*.py`, `hyperparameter_optimization.py` |
| `final_save.py` 의 pkl 저장 | 교수님 `Competition_Code_NeuralNet.py` 의 저장 예시 |
