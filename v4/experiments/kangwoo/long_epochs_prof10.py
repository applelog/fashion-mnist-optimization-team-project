# coding: utf-8
"""
[v4 · 강우] long_epochs_exp08.py 의 400 epoch 학습을 같은 설정 · 같은 seed 로 다시 돌리며, 1 ~ 400 epoch 모델을 하나하나
교수님 test_data.pkl (10장) 로 채점     담당: 강우
- 12-07 밤 실행 (long_epochs_exp08.py) 은 val 만 기록하고 pkl 을 남기지 않아서 다시 학습한다
- k epoch 모델 = 정확히 k × 375 번 갱신한 시점 = Trainer(epochs=k) 로 학습한 모델
  (seed 0 · 53 epoch 는 제출 pkl 과 같은 모델이어야 함 → 가중치를 비교해 확인)
- 교수님 10장 점수는 기록만 한다. 모델 선택에 쓰지 않음 (10장은 test(t10k) 에서 뽑은 것). 학습에는 train 만 사용
- 채점: 변환한 pkl(W1/255)에 0~255 입력 = 변환 전 모델에 입력/255 (교수님 코드와 같은 계산).
  SAVE_EPOCHS 의 pkl 은 저장소 밖에 저장 → 교수님 코드 그대로 다시 실행해 같은 점수인지 확인
실행: v4/experiments/kangwoo 폴더에서  python long_epochs_prof10.py <seed>     (seed 3개를 동시에)
      코드만 확인:                     python long_epochs_prof10.py 0 quick (1,000장 · 2 epoch, quick_ 파일)
준비: 교수님 test_data.pkl 을 PKL_DIR (신경망 팀플/run_logs/long_prof10/) 에 복사해 둔다
결과: ../../results/kangwoo/kangwoo_long_exp08_seed<seed>_prof10.csv (epoch 마다 val, 교수님 10장 정확도, 틀린 번호)
      pkl: run_logs/long_prof10/seed<seed>/network_e<k>.pkl (저장소 밖, git 제외)
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):   # experiments(team_common), v4(common, data)
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import csv, copy, pickle, time
import numpy as np
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정: long_epochs_exp08.py 와 같음 (exp08 e8_r04, epoch 만 400) =====
HIDDEN = [1024, 512, 128]
WEIGHT_INIT = 'he'
OPTIMIZER = 'adam'
LR = 0.0001927194678927587
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}
WEIGHT_DECAY = 9.594154960468419e-06
USE_DROPOUT = True
DROPOUT_RATIO = 0.3014
USE_BATCHNORM = False
EPOCHS = 400
# ========================================================================
SAVE_EPOCHS = [53, 100, 150, 200, 250, 300, 350, 400]    # 이 epoch 만 pkl 저장 (하나 22.6 MB)
PKL_DIR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'run_logs', 'long_prof10'))
SUBMITTED = os.path.join(HERE, '..', '..', 'Competition', 'network_Team13.pkl')   # 제출 pkl (exp08 seed 0 · 53 epoch)


class SafeUnpickler(pickle.Unpickler):
    """pkl 은 교재 common · numpy 객체만 풀도록 (그 밖의 코드는 실행되지 않게)"""
    def find_class(self, module, name):
        if module.startswith(('common.', 'numpy')) or (module, name) == ('collections', 'OrderedDict'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError('허용하지 않는 객체: %s.%s' % (module, name))


def safe_load(path):
    with open(path, 'rb') as f:
        return SafeUnpickler(f).load()


seed = int(sys.argv[1])
QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
epochs = 2 if QUICK else EPOCHS
save_epochs = [epochs] if QUICK else SAVE_EPOCHS
pre = 'quick_' if QUICK else ''

S.check_layers(HIDDEN)
x_train, t_train, x_val, t_val = S.load_train_val(QUICK)       # train / val 만 (t10k 는 읽지 않음)
prof = safe_load(os.path.join(PKL_DIR, 'test_data.pkl'))       # 교수님 예시 10장 (0~255)
x_prof, t_prof = prof['x_test'], np.array(prof['t_test'])
x_prof01 = x_prof / 255.0           # float64 로 나눔 (final_save_minseo.py 와 같음)

np.random.seed(seed)                # long_epochs_exp08.py · final_save_minseo.py 와 같은 순서로 난수 사용
network = MultiLayerNetExtend(input_size=784, hidden_size_list=HIDDEN, output_size=10,
                              activation=S.ACTIVATION, weight_init_std=WEIGHT_INIT,
                              weight_decay_lambda=WEIGHT_DECAY,
                              use_dropout=USE_DROPOUT, dropout_ration=DROPOUT_RATIO,
                              use_batchnorm=USE_BATCHNORM)
optimizer_param = {'lr': LR}
optimizer_param.update(OPTIMIZER_PARAM)
trainer = Trainer(network, x_train, t_train, x_val, t_val,
                  epochs=epochs, mini_batch_size=S.BATCH_SIZE,
                  optimizer=OPTIMIZER, optimizer_param=optimizer_param,
                  evaluate_sample_num_per_epoch=1, verbose=False)   # Trainer 자체 평가는 1장만 (난수를 안 써서 학습은 같고 시간만 줄임)
os.makedirs(os.path.join(PKL_DIR, 'seed%d' % seed), exist_ok=True)
print("seed %d 학습 중... exp08 설정, %d epoch, epoch 마다 교수님 10장 채점" % (seed, epochs), flush=True)


def save_pkl(k, pred):
    """k epoch 모델을 교수님 입력(0~255)에 맞게 변환해 저장 (final_save_minseo.py 3~5 단계와 같음)"""
    net = copy.deepcopy(network)
    net.params['W1'] /= 255.0       # 같은 배열을 쓰는 Affine1 층도 함께 바뀐다
    assert net.layers['Affine1'].W is net.params['W1']
    assert (net.predict(x_prof).argmax(axis=1) == pred).all(), "변환 전후 답이 다름 (epoch %d)" % k
    if seed == 0 and k == 53 and not QUICK:     # 제출 pkl 과 같은 모델인지 (같은 설정 · seed · 갱신 횟수)
        sub = safe_load(SUBMITTED)
        diff = max(np.abs(net.params[key] - sub.params[key]).max() for key in net.params)
        print("  제출 pkl 과 가중치 최대 차이 %.1e" % diff, flush=True)
    net.predict(x_prof[:1])         # 층마다 남아 있는 마지막 입력을 1장짜리로 (용량 줄이기)
    with open(os.path.join(PKL_DIR, 'seed%d' % seed, '%snetwork_e%d.pkl' % (pre, k)), 'wb') as g:
        pickle.dump(net, g, protocol=4)


start = time.time()
with open(S._result_path('kangwoo_long_exp08_seed%d_prof10.csv' % seed, QUICK), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['epoch', 'val_acc', 'prof10_acc', 'prof10_wrong', 'sec'])

    def check(k):
        val = network.accuracy(x_val, t_val)
        pred = network.predict(x_prof01).argmax(axis=1)
        wrong = np.flatnonzero(pred != t_prof)          # 0 부터 센 번호 (지금까지 보고와 같음)
        w.writerow([k, '%.4f' % val, '%.1f' % (1 - len(wrong) / len(t_prof)), ' '.join(map(str, wrong)),
                    '%.0f' % (time.time() - start)])
        f.flush()
        print("  epoch %d (%.0fs) val %.4f 교수님 10장 %d개 맞힘 (틀린 번호 %s)"
              % (k, time.time() - start, val, len(t_prof) - len(wrong), list(wrong)), flush=True)
        if k in save_epochs:
            save_pkl(k, pred)

    ipe = trainer.iter_per_epoch    # 48,000 / 128 = 375
    for i in range(trainer.max_iter):   # = trainer.train() 의 반복문
        if i > 0 and i % ipe == 0:      # 여기까지 i 번 갱신 = 정확히 i / 375 epoch
            check(int(round(i / ipe)))
        trainer.train_step()
    check(epochs)                       # 마지막 epoch (= max_iter 번 갱신)
print("seed %d 끝 (%.0fs)" % (seed, time.time() - start), flush=True)
