# coding: utf-8
"""
v2 실험 설정 + 실행  (안내문 '팀플안내(신경망)-2026.11.04.pdf' 기준)

팀원은 이 파일의 '설정' 부분만 고친다. 학습·기록·분석 코드는 lib.py (고치지 않음).

사용법 (저장소 루트에서)
  python v2/experiments.py list                 단계 목록 보기
  python v2/experiments.py 1a_depth             그 단계 학습 → v2/results/1a_depth.csv
  python v2/experiments.py analyze 1a_depth     비교 분석: 순위 표·학습 곡선·막대 그래프
  python v2/experiments.py analyze all          전체 단계 요약 + 단계별 향상 그래프 (발표용)
  python v2/experiments.py final                최종 학습 → test 한 번 평가 → network_TeamN.pkl 저장
  python v2/experiments.py check                교수님 PC 조건으로 pkl 열어 보기 (test_data.pkl 형식 확인)

진행 순서: 0 → 1a·1b·1c → 2a~2d → 3 → 4 (r1, r2 ...) → final → check
한 단계가 끝나면: analyze 로 판정 → 아래 '결정 기록'에 BASE 한 줄 추가 → 다음 단계
"""

# =====================================================================
# 1. 기준 설정
# =====================================================================
# BASELINE: 0단계 기준 모델. 절대 바꾸지 않는다 → 최종 모델이 얼마나 좋아졌는지 재는 자
# BASE    : 지금까지 결정된 설정. 단계 결론이 나면 아래 '결정 기록'에 한 줄씩 추가한다
#
# 설정 이름 (교재 위치)
#   HIDDEN        은닉층 뉴런 수 리스트, 길이 = 은닉층 수 (최대 5개 → 6층, 안내문 "6층 이하")
#   ACTIVATION    'relu' / 'sigmoid'                                         (3장·5장)
#   WEIGHT_INIT   'he' / 'xavier' / 숫자(표준편차, 예 0.01)                    (6.2)
#   OPTIMIZER     'sgd' / 'momentum' / 'nesterov' / 'adagrad' / 'rmsprpo' / 'adam'   (6.1, rmsprpo 는 교재 코드 철자)
#   LR            학습률
#   BATCH_SIZE    미니배치 크기                                               (4.2.3)
#   USE_BATCHNORM 배치 정규화                                                 (6.3)
#   WEIGHT_DECAY  가중치 감소 λ (0 = 사용 안 함)                                (6.4.2)
#   USE_DROPOUT   드롭아웃                                                    (6.4.3)
#   DROPOUT_RATIO 드롭아웃 비율 (USE_DROPOUT=True 일 때만 의미 있음)

BASELINE = {
    "HIDDEN": [100, 100, 100, 100],  # 5층 (교수님 예제 optimizer_compare 와 같은 구조)
    "ACTIVATION": "relu",
    "WEIGHT_INIT": "he",             # std=0.01 은 이 깊이에서 학습이 안 됨(정확도 10%) → ReLU 기본인 He
    "OPTIMIZER": "sgd",
    "LR": 0.01,
    "BATCH_SIZE": 100,
    "USE_BATCHNORM": False,
    "WEIGHT_DECAY": 0,
    "USE_DROPOUT": False,
    "DROPOUT_RATIO": 0.5,
}

BASE = dict(BASELINE)

# ----- 결정 기록 (단계 결론이 나면 한 줄씩 추가) -----
# 형식: BASE["설정"] = 값   # 날짜 / 단계 / 근거(val 평균±표준편차) / 담당
# 예)   BASE["HIDDEN"] = [256] * 4   # 11-26 / 1a·1b / val 0.889±0.002 (4층 이후 차이 없음) / A


# =====================================================================
# 2. 단계별 실험 설정
# =====================================================================
# 공통 원칙 (비교의 공정성)
#   - candidates: 후보마다 BASE 에서 '바꿀 값만' 적는다 → 차이의 원인을 그 값 하나로 설명 가능
#   - seeds 3개 평균 ± 표준편차로 비교 → 한 번의 우연한 결과로 결론 내리지 않음
#   - 비교 단계는 같은 epoch 예산(10) → 오래 학습한 쪽이 유리해지는 것 방지
#   - test 데이터는 쓰지 않는다 (판단은 모두 val 로)

L = len(BASE["HIDDEN"])   # 현재 기준 은닉층 수 (1b 에서 사용)
SEEDS = [0, 1, 2]

STAGES = {
    # [0] 기준 모델 성능 — 이후 모든 향상 폭을 이 값과 비교
    "0_baseline": {
        "use_baseline": True, "seeds": SEEDS, "epochs": 10,
        "candidates": [{}],
    },

    # [1a] 구조 ① 층 수 (안내문: "모델(구조) 결정을 위한 실험 필요", "6층 이하") — 담당 A
    "1a_depth": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"HIDDEN": [100] * n} for n in range(1, 6)],   # 은닉층 1~5개 = 2~6층
    },

    # [1b] 구조 ② 뉴런 수 — 1a 결론(층 수 L)을 BASE 에 반영한 뒤 실행 — 담당 A
    "1b_width": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"HIDDEN": [w] * L} for w in (64, 128, 256, 512)]
                      + [{"HIDDEN": [512 // 2 ** i for i in range(L)]}],   # 점점 줄어드는 모양
    },

    # [1c] 구조 ③ 활성화 함수 — 각 함수에 맞는 초깃값과 짝지음 (6.2: ReLU→He, Sigmoid→Xavier) — 담당 A
    "1c_activation": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"ACTIVATION": "relu", "WEIGHT_INIT": "he"},
                       {"ACTIVATION": "sigmoid", "WEIGHT_INIT": "xavier"}],
    },

    # [2a] 옵티마이저 (6.1) — 옵티마이저마다 학습률 3개, '각자 최고끼리' 비교 (하나만 주면 불공정) — 담당 B
    "2a_optimizer": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"OPTIMIZER": opt, "LR": lr} for opt, lrs in {
            "sgd":      [0.1, 0.01, 0.001],
            "momentum": [0.1, 0.01, 0.001],
            "adagrad":  [0.1, 0.01, 0.001],
            "adam":     [0.01, 0.001, 0.0001],   # Adam 은 작은 학습률이 기본 (0.001)
        }.items() for lr in lrs],
    },

    # [2b] 가중치 초깃값 (6.2) — 담당 B
    "2b_init": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"WEIGHT_INIT": 0.01}, {"WEIGHT_INIT": "xavier"}, {"WEIGHT_INIT": "he"}],
    },

    # [2c] 배치 정규화 (6.3) — 곡선이 빨리 오르는지(학습 속도)도 함께 본다 — 담당 B
    "2c_batchnorm": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"USE_BATCHNORM": False}, {"USE_BATCHNORM": True}],
    },

    # [2d] 오버피팅 억제: 가중치 감소 / 드롭아웃 (6.4) — 오버피팅은 늦게 드러나므로 epoch 20,
    #      val 과 함께 gap(train − val)이 줄었는지 본다 — 담당 B
    "2d_regularization": {
        "seeds": SEEDS, "epochs": 20,
        "candidates": [{},
                       {"WEIGHT_DECAY": 1e-5}, {"WEIGHT_DECAY": 1e-4},
                       {"USE_DROPOUT": True, "DROPOUT_RATIO": 0.2},
                       {"USE_DROPOUT": True, "DROPOUT_RATIO": 0.5}],
    },

    # [3] 하이퍼파라미터 수동 탐색 (안내문: "수동 탐색 후 ... Randomized Search")
    #     학습률 ×0.1~×10, 배치 크기 → 4단계 탐색 범위를 정하는 근거 — 담당 C
    "3_manual_search": {
        "seeds": SEEDS, "epochs": 10,
        "candidates": [{"LR": BASE["LR"] * s} for s in (0.1, 0.3, 1, 3, 10)]
                      + [{"BATCH_SIZE": b} for b in (50, 200)],
    },

    # [4] Randomized Search (안내문: 필수, 교재 6.5.2~6.5.3) — 담당 C
    #     space 범위 안에서 trials 개를 무작위로 뽑아 짧게(epoch 5) 학습 → analyze 산점도로 좋은 범위 확인
    #     → 범위를 좁힌 "4_random_search_r2" 를 아래에 새로 추가해 반복 (이전 라운드 설정은 지우지 않고 기록으로 남김)
    #     ('log', a, b) 로그 스케일 / ('uniform', a, b) 균등 / ('choice', [..]) 목록 중 하나
    #     trials 60: 무작위 60회면 95% 확률로 상위 5% 조합을 포함 (Bergstra & Bengio, 2012)
    "4_random_search_r1": {
        "seeds": [0], "epochs": 5, "trials": 60, "sample_seed": 101,
        "space": {
            "LR":            ("log", 1e-4, 1e-1),
            "WEIGHT_DECAY":  ("log", 1e-8, 1e-3),
            "DROPOUT_RATIO": ("uniform", 0.1, 0.5),   # BASE 의 USE_DROPOUT 이 True 일 때만 의미 있음
        },
    },
}


# =====================================================================
# 3. 최종 모델 / 제출
# =====================================================================
# 안내문: 최선의 모델 하나 → test 는 성능평가 때만(여기서 한 번) → MultiLayerNetExtend 객체를 pkl 로 제출
FINAL = {
    "TEAM_NO": 1,            # ⚠ 우리 조 번호 → Neural_Net/Competition/network_Team{번호}.pkl
    "EPOCHS": 30,            # 2d 곡선에서 val 이 멈추는 지점을 보고 정한다
    "SEED": 0,
    "USE_FULL_TRAIN": False, # True: 설정 확정 후 train+val 60,000장 전부로 학습 (val 점수는 볼 수 없음)
    "OVERRIDE": {},          # BASE 에서 최종에만 바꿀 값 (보통 비워 둠)
}


# =====================================================================
if __name__ == "__main__":
    import sys
    import lib
    lib.main(sys.argv[1:], BASELINE, BASE, STAGES, FINAL)
