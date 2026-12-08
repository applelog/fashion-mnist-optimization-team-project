# coding: utf-8
"""
[v4 · 강우] v4 최종(exp08) 설정 그대로 epoch 만 계속 늘리면 val 이 더 오르는가     담당: 강우
- exp08 e8_r04 설정 그대로 (BN 끔), seed 0·1·2 를 최대 EPOCHS epoch 까지 (또는 DEADLINE 시각까지) 학습하며
  epoch 마다 val 12,000장 전체를 기록
- k epoch 시점의 기록 = k epoch 로 학습한 모델과 같다 (같은 seed · 같은 난수 순서) → 한 번 길게 돌려 곡선 전체를 얻는다
- 판단은 val 로만. test(t10k) 는 읽지 않는다. 최종 모델은 바꾸지 않는다 (기록용)
- epoch 마다 진행 csv 에 한 줄씩 저장 → 중간에 멈춰도 그때까지의 곡선이 남는다
실행: v4/experiments/kangwoo 폴더에서  python long_epochs_exp08.py <seed>      (seed 3개를 동시에)
      코드만 확인:                     python long_epochs_exp08.py 0 quick (1,000장 · 2 epoch, quick_ 파일)
결과: ../../results/kangwoo/kangwoo_long_exp08_seed<seed>_progress.csv (epoch 마다)
      ../../results/kangwoo/kangwoo_long_exp08_seed<seed>.csv          (끝나면, 다른 결과와 같은 열)
      정리 · 그림: long_epochs_summary.py
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):   # experiments(team_common), v4(common, data)
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import csv, time
import numpy as np
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정: exp08 e8_r04 (v4 최종) 와 같고, epoch 만 늘림 =====
HIDDEN = [1024, 512, 128]
WEIGHT_INIT = 'he'
OPTIMIZER = 'adam'
LR = 0.0001927194678927587
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}
WEIGHT_DECAY = 9.594154960468419e-06
USE_DROPOUT = True
DROPOUT_RATIO = 0.3014
USE_BATCHNORM = False
EPOCHS = 400                        # ← 바꾼 것 하나 (exp08 확인은 55 epoch). 이만큼 또는 DEADLINE 까지
DEADLINE = '2026-12-07 07:55'       # 이 시각이 지나면 그 epoch 까지만 기록하고 멈춤 (아침 8시 보고용)
# ===============================================================

seed = int(sys.argv[1])
QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
epochs = 2 if QUICK else EPOCHS
deadline = time.mktime(time.strptime(DEADLINE, '%Y-%m-%d %H:%M'))

S.check_layers(HIDDEN)
x_train, t_train, x_val, t_val = S.load_train_val(QUICK)     # train / val 만 (test 는 읽지 않음)

np.random.seed(seed)                # 가중치 초깃값 · 미니배치 순서 · 드롭아웃 마스크 고정
network = MultiLayerNetExtend(input_size=784, hidden_size_list=HIDDEN, output_size=10,
                              activation=S.ACTIVATION, weight_init_std=WEIGHT_INIT,
                              weight_decay_lambda=WEIGHT_DECAY,
                              use_dropout=USE_DROPOUT, dropout_ration=DROPOUT_RATIO,
                              use_batchnorm=USE_BATCHNORM)
optimizer_param = {'lr': LR}
optimizer_param.update(OPTIMIZER_PARAM)
trainer = Trainer(network, x_train, t_train, x_val, t_val,
                  epochs=epochs, mini_batch_size=S.BATCH_SIZE,
                  optimizer=OPTIMIZER, optimizer_param=optimizer_param, verbose=False)   # epoch 마다 val 12,000장 전체
print("seed %d 학습 중... exp08 설정, 최대 %d epoch, %s 까지" % (seed, epochs, DEADLINE), flush=True)

progress_path = S._result_path('kangwoo_long_exp08_seed%d_progress.csv' % seed, QUICK)
start = time.time()
stopped = False
with open(progress_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['epoch', 'train_acc', 'val_acc', 'gap', 'sec'])

    def log(ep, tr, va):
        w.writerow([ep, '%.4f' % tr, '%.4f' % va, '%.4f' % (tr - va), '%.0f' % (time.time() - start)])
        f.flush()
        print("  epoch %d (%.0fs) val %.4f train %.4f" % (ep, time.time() - start, va, tr), flush=True)

    for _ in range(trainer.max_iter):   # = trainer.train() 의 반복문, 새로 기록된 epoch 만 바로 저장
        n_eval = len(trainer.test_acc_list)
        trainer.train_step()
        if len(trainer.test_acc_list) > n_eval:
            log(len(trainer.test_acc_list) - 1, trainer.train_acc_list[-1], trainer.test_acc_list[-1])
            if not QUICK and time.time() > deadline:
                stopped = True
                break
    sec = time.time() - start
    if not stopped:                     # 끝까지 학습했으면 학습 직후 (= epochs epoch 시점) 도 기록
        log(epochs, network.accuracy(x_train, t_train), network.accuracy(x_val, t_val))

row = S.result_row(OPTIMIZER, 'long_epochs_exp08', LR, WEIGHT_DECAY, seed, len(trainer.test_acc_list) - 1,
                   trainer.train_acc_list[-1], trainer.test_acc_list[-1], sec,
                   trainer.test_acc_list, trainer.train_acc_list, HIDDEN, OPTIMIZER_PARAM, '')
row.update({'weight_init_std': WEIGHT_INIT, 'use_batchnorm': USE_BATCHNORM,
            'use_dropout': USE_DROPOUT, 'dropout_ratio': DROPOUT_RATIO,
            'stopped_at_deadline': stopped})
S.save_csv('kangwoo_long_exp08_seed%d.csv' % seed, [row], QUICK)
print("seed %d 끝 (%.0fs) | 기록한 마지막 epoch %d%s" % (seed, sec, len(trainer.test_acc_list) - 1,
                                                  ' (시각 도달로 멈춤)' if stopped else ''), flush=True)
