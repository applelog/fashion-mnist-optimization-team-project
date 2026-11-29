# coding: utf-8
"""
[②③④ 단계] 초깃값 · 배치 정규화 · 오버피팅 방지(가중치 감소·드롭아웃)          담당: 강우
(수업 슬라이드 "팀플: 학습관련 기술들"  ② 초깃값 He/Xavier  ③ 배치 정규화 사용 유무
 ④ 오버피팅 방지 가중치 감소·드롭아웃  ⑤ 하이퍼파라미터 최적화 범위 좁힘·랜덤)

교재 6장 코드를 그대로 따른다 (새 클래스·새 기법 없음, 설정 이름도 교재와 같게)
  - 신경망: common/multi_layer_net_extend.py 의 MultiLayerNetExtend
            (weight_init_std, weight_decay_lambda, use_dropout, dropout_ration, use_batchnorm 옵션만 켬)
  - 학습:   common/trainer.py 의 Trainer (교재 overfit_dropout.py 와 같은 사용법)
  - ② 초깃값 비교:      ch06/weight_init_compare.py   (weight_init_std = 'he' / 'xavier')
  - ③ 배치 정규화 비교: ch06/batch_norm_test.py       (use_batchnorm = True / False)
  - ④ 가중치 감소:      ch06/overfit_weight_decay.py  (weight_decay_lambda)
       드롭아웃:        ch06/overfit_dropout.py       (use_dropout, dropout_ratio = 0.2)
  - ⑤ 하이퍼파라미터:   ch06/hyperparameter_optimization.py (__train, 10 ** np.random.uniform(...), 검증 데이터)

순서 (s2_*.py 와 같은 방식)
  1) STEP = 'manual'  : CASES 의 조합을 하나씩 비교 → 무엇이 val 을 올리는지 확인 (한 번에 하나씩 바꿈)
  2) STEP = 'random'  : 1) 에서 고른 조합으로 학습률·가중치 감소·드롭아웃 비율을 무작위로 뽑아 비교
                        (13주 슬라이드: 하이퍼파라미터 = 층별 뉴런 수, 배치 크기, 학습률, 가중치 감소 계수, 드롭아웃 비율)
                        → 출력된 '상위 5개 범위'로 범위를 좁혀 ROUND = 2 로 한 번 더
  3) STEP = 'confirm' : 찾은 최고값을 seed 3개로 다시 학습 → 평균 ± 표준편차

규칙: 이 파일의 '설정'만 고친다 (team_common.py, common/ 은 고치지 않음).
      판단은 검증(val) 정확도로만 한다. test 데이터는 쓰지 않는다.
결과: ../results/<옵티마이저>/<옵티마이저>_reg_manual / _reg_random_r<N> / _reg_confirm .csv·png
      (csv 에 초깃값·배치 정규화·드롭아웃 열이 함께 기록되어 파일 이름만으로 구분하지 않아도 됨)
실행: experiments 폴더에서  python s3_regularization.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # 저장소 최상위 폴더 (common, data)

import time
import numpy as np
import matplotlib.pyplot as plt
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정 (이 파일 담당자만 수정) =====
OPTIMIZER = 'adam'                  # ① 옵티마이저 비교에서 고른 옵티마이저
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}   # 학습률 외 고유 값 (교재 기본값)
HIDDEN = S.HIDDEN                   # 구조 (구조 개선 결과를 쓰려면 여기에 직접 적는다, 6층 이하)
LR = 0.000391                       # ① 에서 찾은 학습률 (1) 수동 비교에서는 고정)
WEIGHT_DECAY = 3.21e-05             # ① 에서 찾은 가중치 감소 계수 (1) 수동 비교에서는 고정)

STEP = 'manual'                     # 'manual' → 'random' → 'confirm' 순서로 바꿔 가며 실행

# 1) 수동 비교: (이름, weight_init_std, use_batchnorm, use_dropout, dropout_ratio)
CASES = [
    ('He',          'he',     False, False, 0.0),   # 기준: 지금까지의 설정
    ('Xavier',      'xavier', False, False, 0.0),   # ② 초깃값 (교재 6.2: ReLU 는 He 권장)
    ('He+BN',       'he',     True,  False, 0.0),   # ③ 배치 정규화
    ('He+DO0.2',    'he',     False, True,  0.2),   # ④ 드롭아웃 (교재 overfit_dropout.py 의 0.2)
    ('He+DO0.3',    'he',     False, True,  0.3),
    ('He+BN+DO0.2', 'he',     True,  True,  0.2),   # ③+④
    ('He+BN+DO0.3', 'he',     True,  True,  0.3),
]

# 2) 무작위 탐색: weight decay = 10 ** uniform(WD_RANGE), lr = 10 ** uniform(LR_RANGE), 드롭아웃 비율 = uniform(DROPOUT_RANGE)
ROUND = 1                           # 범위를 좁혀 다시 할 때 2 (이전 라운드 결과 파일은 남는다)
WEIGHT_INIT_STD = 'he'              # 1) 결과로 정한 초깃값
USE_BATCHNORM = True                # 1) 결과로 정한 배치 정규화 사용 유무
USE_DROPOUT = True                  # 1) 결과로 정한 드롭아웃 사용 유무 (False 면 DROPOUT_RANGE 는 쓰지 않음)
LR_RANGE = (-3.6, -2.8)             # 10^-3.6 ~ 10^-2.8
WD_RANGE = (-6, -3)                 # 10^-6 ~ 10^-3
DROPOUT_RANGE = (0.1, 0.5)          # 드롭아웃 비율 범위
SAMPLE_SEED = 200                   # 무작위로 뽑는 값의 seed (같은 seed = 같은 후보 → 재현 가능)

# 3) 확인: 2) 에서 찾은 최고값
BEST_LR = 0.000391
BEST_WD = 3.21e-05
BEST_DROPOUT_RATIO = 0.2            # USE_DROPOUT = False 면 쓰지 않음

QUICK = False                       # True: 데이터 1,000장·1 epoch 로 코드만 확인 (결과는 quick_ 파일)
# =========================================


# 0. 데이터 (train / val 만, test 는 읽지 않음) ==========
x_train, t_train, x_val, t_val = S.load_train_val(QUICK)
S.check_layers(HIDDEN)


def __train(weight_init_std, use_batchnorm, use_dropout, dropout_ratio, lr, weight_decay, epochs, seed=0):
    """교재 hyperparameter_optimization.py 의 __train 에 overfit_dropout.py · batch_norm_test.py 의 옵션을 더한 것.
    Trainer 의 test 자리에 검증 데이터를 넣는다 (test 데이터는 쓰지 않음)."""
    np.random.seed(seed)            # 가중치 초깃값·미니배치 순서·드롭아웃 마스크 고정 → 같은 seed 면 같은 결과
    network = MultiLayerNetExtend(input_size=784, hidden_size_list=HIDDEN, output_size=10,
                                  activation=S.ACTIVATION, weight_init_std=weight_init_std,
                                  weight_decay_lambda=weight_decay,
                                  use_dropout=use_dropout, dropout_ration=dropout_ratio,
                                  use_batchnorm=use_batchnorm)
    optimizer_param = {'lr': lr}
    optimizer_param.update(OPTIMIZER_PARAM)
    trainer = Trainer(network, x_train, t_train, x_val, t_val,
                      epochs=epochs, mini_batch_size=S.BATCH_SIZE,
                      optimizer=OPTIMIZER, optimizer_param=optimizer_param, verbose=False)
    start = time.time()
    trainer.train()
    sec = time.time() - start

    # Trainer 는 epoch 시작 때만 기록하므로, 학습이 끝난 직후 정확도를 따로 계산 (val 12,000장 전체)
    # accuracy 는 train_flg=False 로 예측 → 드롭아웃은 꺼지고, 배치 정규화는 학습 때 모은 평균·분산을 쓴다 (교재 layers.py)
    val_acc = network.accuracy(x_val, t_val)
    train_acc = network.accuracy(x_train, t_train)
    return trainer.test_acc_list + [val_acc], trainer.train_acc_list + [train_acc], val_acc, train_acc, sec


def __row(step, weight_init_std, use_batchnorm, use_dropout, dropout_ratio, lr, weight_decay, seed, epochs, result, round_no=''):
    """결과 한 줄: s2_*.py 와 같은 열 + 초깃값·배치 정규화·드롭아웃"""
    val_acc_list, train_acc_list, val_acc, train_acc, sec = result
    row = S.result_row(OPTIMIZER, step, lr, weight_decay, seed, epochs, train_acc, val_acc, sec,
                       val_acc_list, train_acc_list, HIDDEN, OPTIMIZER_PARAM, round_no)
    row.update({'weight_init_std': weight_init_std, 'use_batchnorm': use_batchnorm,
                'use_dropout': use_dropout, 'dropout_ratio': round(dropout_ratio, 4) if use_dropout else 0})
    return row


if STEP == 'manual':
    # 1) 수동 비교: 한 번에 하나씩 켜 본다 (교재 weight_init_compare.py, batch_norm_test.py, overfit_dropout.py) ==========
    epochs = 1 if QUICK else S.EPOCHS_MANUAL
    rows, curves = [], {}
    for name, weight_init_std, use_batchnorm, use_dropout, dropout_ratio in CASES:
        result = __train(weight_init_std, use_batchnorm, use_dropout, dropout_ratio, LR, WEIGHT_DECAY, epochs)
        print("%-12s | val acc:%.4f, train acc:%.4f, gap:%.4f (%.0fs)"
              % (name, result[2], result[3], result[3] - result[2], result[4]))
        rows.append(__row('reg_manual', weight_init_std, use_batchnorm, use_dropout, dropout_ratio,
                          LR, WEIGHT_DECAY, 0, epochs, result))
        curves[name] = (result[0], result[1])
    S.save_csv('%s_reg_manual.csv' % OPTIMIZER, rows, QUICK)
    best = max(range(len(rows)), key=lambda i: rows[i]['val_acc'])
    print("→ 가장 좋은 조합: %s (val acc %.4f). 이 조합으로 WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT 을 정하고 STEP = 'random'"
          % (CASES[best][0], rows[best]['val_acc']))
    S.plot_curves(curves, '%s init / batchnorm / dropout' % OPTIMIZER, '%s_reg_manual.png' % OPTIMIZER, QUICK)

elif STEP == 'random':
    # 2) 무작위 탐색 (교재 hyperparameter_optimization.py + 드롭아웃 비율) ==========
    optimization_trial = 2 if QUICK else S.RANDOM_TRIAL
    epochs = 1 if QUICK else S.EPOCHS_RANDOM

    # 탐색할 값을 먼저 모두 뽑아 둔다 (학습할 때 seed 를 고정하므로, 값 뽑기와 학습의 난수를 분리)
    np.random.seed(SAMPLE_SEED + ROUND)
    samples = []
    for _ in range(optimization_trial):
        # 탐색한 하이퍼파라미터의 범위 지정 (교재와 같은 방식) ===============
        weight_decay = 10 ** np.random.uniform(WD_RANGE[0], WD_RANGE[1])
        lr = 10 ** np.random.uniform(LR_RANGE[0], LR_RANGE[1])
        dropout_ratio = np.random.uniform(DROPOUT_RANGE[0], DROPOUT_RANGE[1]) if USE_DROPOUT else 0.0
        samples.append((lr, weight_decay, dropout_ratio))

    rows = []
    for i, (lr, weight_decay, dropout_ratio) in enumerate(samples):
        result = __train(WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT, dropout_ratio, lr, weight_decay, epochs)
        print("[%d/%d] val acc:%.4f | lr:%.2e, weight decay:%.2e, dropout:%.3f (%.0fs)"
              % (i + 1, len(samples), result[2], lr, weight_decay, dropout_ratio, result[4]))
        rows.append(__row('reg_random', WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT, dropout_ratio,
                          lr, weight_decay, 0, epochs, result, ROUND))
    S.save_csv('%s_reg_random_r%d.csv' % (OPTIMIZER, ROUND), rows, QUICK)
    S.print_top(rows)
    if USE_DROPOUT:
        top = sorted(rows, key=lambda r: r['val_acc'], reverse=True)[:5]
        print("상위 %d개 드롭아웃 범위 → DROPOUT_RANGE = (%.2f, %.2f),  가장 좋은 값 → BEST_DROPOUT_RATIO = %.3f"
              % (len(top), min(r['dropout_ratio'] for r in top), max(r['dropout_ratio'] for r in top), top[0]['dropout_ratio']))
    S.plot_random(rows, '%s reg random search round %d' % (OPTIMIZER, ROUND), '%s_reg_random_r%d' % (OPTIMIZER, ROUND), QUICK)

elif STEP == 'confirm':
    # 3) 확인: 같은 설정을 seed 3개로 → 평균 ± 표준편차 ==========
    epochs = 1 if QUICK else S.EPOCHS_CONFIRM
    rows, curves = [], {}
    for seed in S.SEEDS:
        result = __train(WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT, BEST_DROPOUT_RATIO, BEST_LR, BEST_WD, epochs, seed)
        print("seed %d | val acc:%.4f, train acc:%.4f (%.0fs)" % (seed, result[2], result[3], result[4]))
        rows.append(__row('reg_confirm', WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT, BEST_DROPOUT_RATIO,
                          BEST_LR, BEST_WD, seed, epochs, result))
        curves['seed %d' % seed] = (result[0], result[1])
    S.save_csv('%s_reg_confirm.csv' % OPTIMIZER, rows, QUICK)
    vals = [r['val_acc'] for r in rows]
    print("=========== %s 최종: 초깃값 %s, 배치 정규화 %s, 드롭아웃 %s(%g), lr %g, weight decay %g ==========="
          % (OPTIMIZER, WEIGHT_INIT_STD, USE_BATCHNORM, USE_DROPOUT, BEST_DROPOUT_RATIO, BEST_LR, BEST_WD))
    print("val acc %.4f ± %.4f (seed %d개)" % (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0, len(vals)))
    S.plot_curves(curves, '%s reg confirm (BN=%s, dropout=%s %g)' % (OPTIMIZER, USE_BATCHNORM, USE_DROPOUT, BEST_DROPOUT_RATIO),
                  '%s_reg_confirm.png' % OPTIMIZER, QUICK)

else:
    raise ValueError("STEP 은 'manual', 'random', 'confirm' 중 하나")

plt.show()
