# coding: utf-8
"""
[한민서 개인 산출물] exp07 파라미터 전용 튜닝 최종 모델을 network_Team13_minseo.pkl 로 저장
- 공용 final_save.py / results/final/ 를 건드리지 않고 팀원 각자 산출물을 독립적으로 테스트·비교하기 위함
- 설정: BN=False, Dropout=True, ReLU, He, Adam 유지 (새 기법 추가 없이 파라미터만 튜닝)
- 실행: experiments 또는 experiments/minseoHan 폴더에서  python final_save_minseo.py
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(HERE, '..'))
ROOT_DIR = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (EXP_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import pickle
import numpy as np
import matplotlib.pyplot as plt
from data import mnist_reader
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정: exp07 Stage 3 3-seed 확인 최고 모델 (한민서) =====
TEAM_NO = 13

HIDDEN = [1024, 512, 128]                   # 구조 (exp06/07 튜닝 결과: 139.6만 파라미터)
ACTIVATION = 'relu'
WEIGHT_INIT = 'he'                          # ② 가중치 초깃값
OPTIMIZER = 'adam'                          # ① 옵티마이저
LR = 2.5e-04
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}
WEIGHT_DECAY = 1.0e-05                      # ④ 가중치 감소
USE_BATCHNORM = False                       # ③ 배치 정규화 미사용 유지
USE_DROPOUT = True                          # ④ 드롭아웃
DROPOUT_RATIO = 0.24
BATCH_SIZE = S.BATCH_SIZE
EPOCHS = 42                                 # exp07 Stage 3 (val 0.9042 ± 0.0018, ep40~42 안정 구간 0.9035~0.9042)
SEED = 0
USE_VAL_FOR_TRAIN = False                   # True: 설정 확정 후 train+val 60,000장 전부로 학습 (이때 val 점수는 볼 수 없음)

QUICK = False                               # True: 데이터 1,000장·1 epoch 로 코드만 확인
# ===============================================================


# 0. 데이터 (학습은 train / val 만) ==========
S.check_layers(HIDDEN)
x_train, t_train, x_val, t_val = S.load_train_val(QUICK)
if USE_VAL_FOR_TRAIN:
    x_train = np.concatenate([x_train, x_val])
    t_train = np.concatenate([t_train, t_val])
epochs = 1 if QUICK else EPOCHS


# 1. 학습 ==========
np.random.seed(SEED)
network = MultiLayerNetExtend(input_size=784, hidden_size_list=HIDDEN, output_size=10,
                              activation=ACTIVATION, weight_init_std=WEIGHT_INIT,
                              weight_decay_lambda=WEIGHT_DECAY, use_dropout=USE_DROPOUT,
                              dropout_ration=DROPOUT_RATIO, use_batchnorm=USE_BATCHNORM)
optimizer_param = {'lr': LR}
optimizer_param.update(OPTIMIZER_PARAM)
trainer = Trainer(network, x_train, t_train, x_val, t_val,
                  epochs=epochs, mini_batch_size=BATCH_SIZE,
                  optimizer=OPTIMIZER, optimizer_param=optimizer_param, verbose=False)
print("학습 중... (%d층 %s, %s lr %g, %d epoch)" % (len(HIDDEN) + 1, HIDDEN, OPTIMIZER, LR, epochs))
trainer.train()

train_acc = network.accuracy(x_train, t_train)
val_acc = None if USE_VAL_FOR_TRAIN else network.accuracy(x_val, t_val)
print("train acc: %.4f" % train_acc + ("" if val_acc is None else "   val acc: %.4f" % val_acc))


# 2. 성능평가: test 는 여기서 한 번만 ==========
x_test, t_test = mnist_reader.load_mnist(S.DATA_DIR, kind='t10k')   # 0~255 원본 (교수님 test_data.pkl 과 같은 형식)
if QUICK:
    x_test, t_test = x_test[:200], t_test[:200]
x_test_01 = x_test / 255.0          # float64 로 나눠야 아래 변환 전후 비교가 반올림 오차 없이 정확함
score_before = network.predict(x_test_01)
test_acc = network.accuracy(x_test_01, t_test)


# 3. 교수님 입력(0~255)에 맞게 변환 ==========
network.params['W1'] /= 255.0       # 제자리 나눗셈 → 같은 배열을 쓰는 Affine1 층도 함께 바뀐다
assert network.layers['Affine1'].W is network.params['W1']
score_after = network.predict(x_test)
rel_err = np.abs(score_before - score_after).max() / np.abs(score_before).max()
assert rel_err < 1e-6 and (score_before.argmax(axis=1) == score_after.argmax(axis=1)).all(), \
    "변환 전후 결과가 다릅니다 (상대 오차 %.1e)" % rel_err
test_acc_raw = network.accuracy(x_test, t_test)
print("test acc: %.4f (0~1 입력)  →  변환 후 %.4f (0~255 입력, 교수님 방식)" % (test_acc, test_acc_raw))


# 4. 용량 줄이기 ==========
network.predict(x_test[:1])         # 층마다 남아 있는 마지막 입력을 1장짜리로 바꾼다


# 5. 저장 (개인 산출물 이름: network_Team13_minseo.pkl) ==========
pkl_name = 'network_Team%d_minseo%s.pkl' % (TEAM_NO, '_quick' if QUICK else '')
pkl_path = os.path.join(S.HERE, '..', 'Competition', pkl_name)
with open(pkl_path, 'wb') as f:
    pickle.dump(network, f, protocol=4)   # protocol 4: 파이썬 3.4 이상이면 어디서나 열림
pkl_mb = os.path.getsize(pkl_path) / 1e6
print("저장: %s (%.1f MB)" % (os.path.abspath(pkl_path), pkl_mb))
print("확인: Competition 폴더에서  python check_Team13.py " + pkl_name)

S.save_csv('minseoHan_07_final.csv', [{
    'team_no': TEAM_NO, 'hidden': str(HIDDEN), 'activation': ACTIVATION, 'weight_init': WEIGHT_INIT,
    'optimizer': OPTIMIZER, 'lr': LR, 'optimizer_param': str(OPTIMIZER_PARAM), 'weight_decay': WEIGHT_DECAY,
    'use_batchnorm': USE_BATCHNORM, 'use_dropout': USE_DROPOUT, 'dropout_ratio': DROPOUT_RATIO,
    'batch_size': BATCH_SIZE, 'epochs': epochs, 'seed': SEED, 'use_val_for_train': USE_VAL_FOR_TRAIN,
    'train_acc': round(float(train_acc), 4), 'val_acc': '' if val_acc is None else round(float(val_acc), 4),
    'test_acc': round(float(test_acc_raw), 4), 'pkl': pkl_name, 'pkl_mb': round(pkl_mb, 2),
}], QUICK)


# 6. 학습 곡선 ==========
if not USE_VAL_FOR_TRAIN:
    S.plot_curves({'final_minseo_exp07': (trainer.test_acc_list + [val_acc], trainer.train_acc_list + [train_acc])},
                  'final model minseo exp07 (%s)' % OPTIMIZER, 'minseoHan_07_final.png', QUICK)
    plt.show()
