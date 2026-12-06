# coding: utf-8
"""
[v4 · 강우] v4 최종(한민서 exp08 e8_r04) 설정에서 배치 정규화만 켰을 때 val 이 어떻게 되는가     담당: 강우
- 한 번에 하나만 바꾼다: use_batchnorm False → True (나머지 설정 · 데이터 분할 · seed · epoch 은 exp08 과 같음)
- 학습 코드는 v3 s3_regularization.py 의 __train 과 같다 (교재 MultiLayerNetExtend + Trainer, Trainer 의 test 자리에 val)
- 판단은 val 로만. test(t10k) 는 이 파일에서 읽지 않는다
- seed 0 은 53 epoch 시점 모델을 교수님 입력(0~255)에 맞춰 ../../Competition/network_Team13_bn.pkl 로 저장
  (exp08 최종 pkl 과 같은 변환: W1 /= 255, 층에 남은 입력을 1장으로) → 교수님 코드로 따로 확인
실행: v4/experiments/kangwoo 폴더에서  python bn_on_exp08.py <seed>        (seed 3개를 동시에 돌리면 됨)
      코드만 확인:                     python bn_on_exp08.py 0 quick   (1,000장 · 1 epoch, quick_ 파일)
결과: ../../results/kangwoo/kangwoo_bn_exp08_seed<seed>.csv
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):   # experiments(team_common), v4(common, data)
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import copy, pickle, time
import numpy as np
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정: exp08 e8_r04 (v4 최종) 와 같고, 배치 정규화만 켬 =====
HIDDEN = [1024, 512, 128]
WEIGHT_INIT = 'he'
OPTIMIZER = 'adam'
LR = 0.0001927194678927587
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}
WEIGHT_DECAY = 9.594154960468419e-06
USE_DROPOUT = True
DROPOUT_RATIO = 0.3014
USE_BATCHNORM = True                # ← 바꾼 것 하나 (exp08 은 False)
EPOCHS = 55                         # exp08 확인과 같음 (곡선을 epoch 별로 기록)
SAVE_EPOCH = 53                     # exp08 최종 pkl 과 같은 epoch 에서 seed 0 모델 저장
# =====================================================================

seed = int(sys.argv[1])
QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
epochs, save_epoch = (1, 1) if QUICK else (EPOCHS, SAVE_EPOCH)

# 0. 데이터 (train / val 만, test 는 읽지 않음) ==========
S.check_layers(HIDDEN)
x_train, t_train, x_val, t_val = S.load_train_val(QUICK)

# 1. 학습 (s3_regularization.__train 과 같은 방식) ==========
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
                  optimizer=OPTIMIZER, optimizer_param=optimizer_param, verbose=False)
print("seed %d 학습 중... %s, BN=%s, lr %.3e, %d epoch" % (seed, HIDDEN, USE_BATCHNORM, LR, epochs), flush=True)
start = time.time()
snapshot = None
save_iter = int(save_epoch * trainer.iter_per_epoch)
for _ in range(trainer.max_iter):   # = trainer.train() 의 반복문. SAVE_EPOCH 시점 모델만 따로 복사해 둔다
    n_eval = len(trainer.test_acc_list)
    trainer.train_step()
    if seed == 0 and trainer.current_iter == save_iter:
        snapshot = copy.deepcopy(network)   # epochs=SAVE_EPOCH 로 학습한 것과 같은 모델 (난수 순서가 같음)
    if len(trainer.test_acc_list) > n_eval:  # 진행 로그: 방금 기록된 val (= 그때까지 마친 epoch 수 기준)
        print("  epoch %d 까지 (%.0fs) val %.4f" % (len(trainer.test_acc_list) - 1, time.time() - start,
                                               trainer.test_acc_list[-1]), flush=True)
sec = time.time() - start

# Trainer 는 epoch 시작 때만 기록하므로 학습 직후 정확도를 따로 (val 12,000장 전체) — s3_regularization 과 같음
val_acc = network.accuracy(x_val, t_val)
train_acc = network.accuracy(x_train, t_train)
val_curve = trainer.test_acc_list + [val_acc]
train_curve = trainer.train_acc_list + [train_acc]
row = S.result_row(OPTIMIZER, 'bn_on_exp08', LR, WEIGHT_DECAY, seed, epochs, train_acc, val_acc, sec,
                   val_curve, train_curve, HIDDEN, OPTIMIZER_PARAM, '')
row.update({'weight_init_std': WEIGHT_INIT, 'use_batchnorm': USE_BATCHNORM,
            'use_dropout': USE_DROPOUT, 'dropout_ratio': DROPOUT_RATIO})
S.save_csv('kangwoo_bn_exp08_seed%d.csv' % seed, [row], QUICK)
print("seed %d 끝 (%.0fs) | %d epoch val %.4f | 마지막 epoch val %.4f, train %.4f"
      % (seed, sec, save_epoch, val_curve[save_epoch], val_acc, train_acc), flush=True)

# 2. seed 0: SAVE_EPOCH 모델을 교수님 입력(0~255)에 맞춰 저장 (test 데이터는 쓰지 않고 val 로 변환 확인) ==========
if seed == 0 and snapshot is not None:
    net = snapshot
    snap_val = net.accuracy(x_val, t_val)
    x_raw = x_val * 255.0                       # val 을 0~255 로 되돌려 변환 전후 비교
    score_before = net.predict(x_val)
    net.params['W1'] /= 255.0                   # (x/255)·W1 = x·(W1/255), 배치 정규화는 Affine 뒤라 그대로
    assert net.layers['Affine1'].W is net.params['W1']
    score_after = net.predict(x_raw)
    rel_err = np.abs(score_before - score_after).max() / np.abs(score_before).max()
    assert rel_err < 1e-6 and (score_before.argmax(axis=1) == score_after.argmax(axis=1)).all(), rel_err
    net.predict(x_raw[:1])                      # 층에 남은 마지막 입력을 1장짜리로 (용량 줄이기)
    pkl_path = os.path.join(HERE, '..', '..', 'Competition', 'network_Team13_bn%s.pkl' % ('_quick' if QUICK else ''))
    with open(pkl_path, 'wb') as f:
        pickle.dump(net, f, protocol=4)
    print("seed 0 · %d epoch 모델 저장: %s (%.1f MB) | val %.4f, 0~255 변환 상대오차 %.1e"
          % (save_epoch, os.path.abspath(pkl_path), os.path.getsize(pkl_path) / 1e6, snap_val, rel_err), flush=True)
