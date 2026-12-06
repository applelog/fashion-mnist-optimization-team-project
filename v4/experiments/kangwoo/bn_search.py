# coding: utf-8
"""
[v4 · 강우] 배치 정규화를 켠 채 학습률 · 드롭아웃 다시 찾기     담당: 강우
- 배경: exp08 설정 그대로 BN 만 켜면 53 epoch val 0.8999 ± 0.0014 → exp08(0.9064) 보다 낮음 (bn_on_exp08.py)
  교재 6.3.1: BN 은 학습을 빨리 진행하고 오버피팅을 억제(드롭아웃 필요성 감소) → BN 에 맞는 lr · 드롭아웃이 다를 수 있다
- 고정 (exp08 과 같음): 구조 [1024, 512, 128] · Adam(β1 0.9, β2 0.999) · He · 가중치 감소 9.594e-6 · 배치 128
  바꾸는 것: BN 켬 + 학습률 · 드롭아웃 비율만 다시 탐색
- stage1 (무작위 탐색, 교재 6.5.3): lr = 10^uniform(LR_LOG), 드롭아웃 = uniform(DO_RANGE) 를 TRIALS 번
         seed 0 · STAGE1_EPOCHS epoch, 순위는 학습 끝의 val (12,000장 전체)
- stage2 (확인): stage1 상위 2개(서로 다른 설정)를 seed 0·1·2 × STAGE2_EPOCHS epoch, epoch 마다 val 12,000장 전체
- 데이터: train 48,000 / val 12,000 (분할 seed 0). test(t10k) 는 이 파일에서 읽지 않는다. 판단은 val 로만
실행: v4/experiments/kangwoo 폴더에서  python bn_search.py stage1   →   python bn_search.py stage2
      코드만 확인:                     python bn_search.py stage1 quick   (1,000장 · 1 epoch · 2회, quick_ 파일)
결과: ../../results/kangwoo/kangwoo_bnsearch_stage1.csv · .png,  kangwoo_bnsearch_stage2.csv · .png
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):   # experiments(team_common), v4(common, data)
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== 설정 =====
HIDDEN = [1024, 512, 128]               # exp08 과 같음
WEIGHT_INIT = 'he'
OPTIMIZER = 'adam'
OPTIMIZER_PARAM = {'beta1': 0.9, 'beta2': 0.999}
WEIGHT_DECAY = 9.594154960468419e-06    # exp08 과 같음 (고정)
USE_BATCHNORM = True

LR_LOG = (-3.7, -2.5)                   # 학습률 2.0e-4 ~ 3.2e-3 (아래 끝 = exp08 의 1.93e-4 근처, BN 은 큰 lr 도 견딤)
DO_RANGE = (0.1, 0.5)                   # 교재 overfit_dropout 예제 0.2, Srivastava et al.(2014) 은닉층 0.5 를 포함
TRIALS = 18                             # stage1 시도 횟수
STAGE1_EPOCHS = 20
STAGE1_EVAL_SAMPLE = 2000               # stage1 의 epoch 별 기록은 앞 2,000장 (시간 절약, 한민서 exp08 stage1 과 같음)
STAGE2_EPOCHS = 55                      # exp08 확인과 같음
SAVE_EPOCH = 53                         # save: exp08 · exp08+BN 과 같은 epoch 에서 seed 0 모델을 pkl 로
SEARCH_SEED = 1205                      # 무작위 탐색 값 뽑기 고정 (다시 돌려도 같은 18개)
WORKERS = 3                             # 동시에 학습할 프로세스 수
# ================

_DATA = None


def _init(quick):
    global _DATA
    _DATA = S.load_train_val(quick)


def train_one(job):
    """설정 1개를 학습하고 csv 한 줄(dict)을 돌려준다. 학습 방식은 bn_on_exp08.py 와 같음"""
    x_train, t_train, x_val, t_val = _DATA
    np.random.seed(job['seed'])         # 가중치 초깃값 · 미니배치 순서 · 드롭아웃 마스크 고정
    network = MultiLayerNetExtend(input_size=784, hidden_size_list=HIDDEN, output_size=10,
                                  activation=S.ACTIVATION, weight_init_std=WEIGHT_INIT,
                                  weight_decay_lambda=WEIGHT_DECAY,
                                  use_dropout=True, dropout_ration=job['dropout'],
                                  use_batchnorm=USE_BATCHNORM)
    optimizer_param = {'lr': job['lr']}
    optimizer_param.update(OPTIMIZER_PARAM)
    trainer = Trainer(network, x_train, t_train, x_val, t_val,
                      epochs=job['epochs'], mini_batch_size=S.BATCH_SIZE,
                      optimizer=OPTIMIZER, optimizer_param=optimizer_param,
                      evaluate_sample_num_per_epoch=job['eval_sample'], verbose=False)
    start = time.time()
    trainer.train()
    sec = time.time() - start
    val_acc = network.accuracy(x_val, t_val)        # 학습 직후 정확도 (val 12,000장 전체)
    train_acc = network.accuracy(x_train, t_train)
    row = S.result_row(OPTIMIZER, job['step'], job['lr'], WEIGHT_DECAY, job['seed'], job['epochs'],
                       train_acc, val_acc, sec, trainer.test_acc_list + [val_acc],
                       trainer.train_acc_list + [train_acc], HIDDEN, OPTIMIZER_PARAM, job['round'])
    row.update({'name': job['name'], 'weight_init_std': WEIGHT_INIT, 'use_batchnorm': USE_BATCHNORM,
                'use_dropout': True, 'dropout_ratio': job['dropout']})
    return (row, network) if job.get('keep') else row


def run(jobs, filename, quick):
    rows = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_init, initargs=(quick,)) as ex:
        futures = {ex.submit(train_one, job): i for i, job in enumerate(jobs)}
        for n, fut in enumerate(as_completed(futures), 1):
            r = rows[futures[fut]] = fut.result()
            print("[%2d/%2d] %s seed %d | val %.4f train %.4f | lr %.3e dropout %.4f (%.0fs)"
                  % (n, len(jobs), r['name'], r['seed'], r['val_acc'], r['train_acc'], r['lr'],
                     r['dropout_ratio'], r['sec']), flush=True)
            S.save_csv(filename, [r for r in rows if r], quick)   # 중간에 멈춰도 끝난 결과는 남게 매번 저장
    return rows


def stage1(quick):
    trials, epochs = (2, 1) if quick else (TRIALS, STAGE1_EPOCHS)
    np.random.seed(SEARCH_SEED)
    jobs = []
    for i in range(trials):
        lr = 10 ** np.random.uniform(*LR_LOG)
        dropout = round(float(np.random.uniform(*DO_RANGE)), 4)
        jobs.append({'name': 'bn_r%02d' % (i + 1), 'step': 'bn_search_stage1', 'round': 1, 'lr': lr,
                     'dropout': dropout, 'seed': 0, 'epochs': epochs, 'eval_sample': STAGE1_EVAL_SAMPLE})
    print("stage1: BN 켬, 무작위 탐색 %d회 × %d epoch (seed 0)" % (trials, epochs), flush=True)
    rows = run(jobs, 'kangwoo_bnsearch_stage1.csv', quick)

    print("--- stage1 순위 (val 12,000장) ---")
    for i, r in enumerate(sorted(rows, key=lambda r: r['val_acc'], reverse=True), 1):
        print("%2d. %s | val %.4f train %.4f gap %.4f | lr %.3e dropout %.4f"
              % (i, r['name'], r['val_acc'], r['train_acc'], r['gap'], r['lr'], r['dropout_ratio']))

    plt.figure(figsize=(10, 4))
    for j, (key, label) in enumerate((('lr', 'learning rate'), ('dropout_ratio', 'dropout ratio'))):
        plt.subplot(1, 2, j + 1)
        plt.scatter([r[key] for r in rows], [r['val_acc'] for r in rows])
        if key == 'lr':
            plt.xscale('log')
        plt.xlabel(label)
        plt.ylabel('val acc')
        plt.grid(alpha=0.3)
    plt.suptitle('BN on: random search (seed 0, %d epoch, val 12,000)' % epochs)
    S.save_fig('kangwoo_bnsearch_stage1.png', quick)
    plt.close('all')


def stage2(quick):
    s1 = S.read_csv(('quick_' if quick else '') + 'kangwoo_bnsearch_stage1.csv')
    ranked = sorted(s1, key=lambda r: r['val_acc'], reverse=True)
    c1 = ranked[0]
    c2 = next((r for r in ranked[1:]       # 1위와 lr 이 1.26배 이상 또는 드롭아웃이 0.05 이상 다른 것
               if abs(np.log10(r['lr'] / c1['lr'])) >= 0.1
               or abs(float(r['dropout_ratio']) - float(c1['dropout_ratio'])) >= 0.05), None)
    cands = [c for c in (c1, c2) if c]
    epochs = 1 if quick else STAGE2_EPOCHS
    jobs = []
    for k, c in enumerate(cands, 1):
        print("후보 %d (%s): stage1 val %.4f | lr %.4e, dropout %s" % (k, c['name'], c['val_acc'], c['lr'], c['dropout_ratio']))
        for seed in S.SEEDS:
            jobs.append({'name': 'bn_c%d_s%d' % (k, seed), 'step': 'bn_search_stage2', 'round': k, 'lr': c['lr'],
                         'dropout': float(c['dropout_ratio']), 'seed': seed, 'epochs': epochs, 'eval_sample': None})
    print("stage2: 후보 %d개 × seed %s × %d epoch" % (len(cands), S.SEEDS, epochs), flush=True)
    rows = run(jobs, 'kangwoo_bnsearch_stage2.csv', quick)

    curves = {}
    for k in range(1, len(cands) + 1):
        sub = [r for r in rows if r['round'] == k]
        v = np.array([S.curve(r['val_curve']) for r in sub])
        t = np.array([S.curve(r['train_curve']) for r in sub])
        m, sd, tm = v.mean(axis=0), v.std(axis=0, ddof=1), t.mean(axis=0)
        best = int(np.argmax(m[1:])) + 1
        print("\n[후보 %d] 평균 곡선 최고: %d epoch val %.4f ± %.4f (train %.4f)" % (k, best, m[best], sd[best], tm[best]))
        for e in list(range(10, len(m), 5)) + [len(m) - 1]:
            print("  %2d epoch: val %.4f ± %.4f (seed %s) | train %.4f gap %.4f"
                  % (e, m[e], sd[e], ' '.join('%.4f' % x for x in v[:, e]), tm[e], tm[e] - m[e]))
        curves['cand%d mean' % k] = (m.tolist(), tm.tolist())
    S.plot_curves(curves, 'BN on: top-2 confirm (seed 0,1,2)', 'kangwoo_bnsearch_stage2.png', quick)
    plt.close('all')


def save(k, quick):
    """stage2 후보 k 를 seed 0 · SAVE_EPOCH epoch 로 다시 학습해 교수님 입력(0~255)에 맞춘 pkl 로 저장
    (같은 seed 라 stage2 seed 0 의 SAVE_EPOCH 시점과 같은 모델. 변환은 bn_on_exp08.py 와 같음. test 데이터는 쓰지 않음)"""
    import pickle
    c = [r for r in S.read_csv(('quick_' if quick else '') + 'kangwoo_bnsearch_stage2.csv')
         if r['round'] == str(k) and r['seed'] == '0'][0]
    _init(quick)
    epochs = 1 if quick else SAVE_EPOCH
    print("후보 %d 저장용 학습: lr %.4e, dropout %s, seed 0, %d epoch" % (k, c['lr'], c['dropout_ratio'], epochs), flush=True)
    row, net = train_one({'name': 'bn_c%d_save' % k, 'step': 'bn_search_save', 'round': k, 'lr': c['lr'],
                          'dropout': float(c['dropout_ratio']), 'seed': 0, 'epochs': epochs,
                          'eval_sample': STAGE1_EVAL_SAMPLE, 'keep': True})
    S.save_csv('kangwoo_bnsearch_save_c%d.csv' % k, [row], quick)

    x_val = _DATA[2]
    x_raw = x_val * 255.0                       # val 을 0~255 로 되돌려 변환 전후 비교
    score_before = net.predict(x_val)
    net.params['W1'] /= 255.0                   # (x/255)·W1 = x·(W1/255), 배치 정규화는 Affine 뒤라 그대로
    assert net.layers['Affine1'].W is net.params['W1']
    score_after = net.predict(x_raw)
    rel_err = np.abs(score_before - score_after).max() / np.abs(score_before).max()
    assert rel_err < 1e-6 and (score_before.argmax(axis=1) == score_after.argmax(axis=1)).all(), rel_err
    net.predict(x_raw[:1])                      # 층에 남은 마지막 입력을 1장짜리로 (용량 줄이기)
    pkl_path = os.path.join(HERE, '..', '..', 'Competition', 'network_Team13_bnsearch_c%d%s.pkl' % (k, '_quick' if quick else ''))
    with open(pkl_path, 'wb') as f:
        pickle.dump(net, f, protocol=4)
    print("후보 %d · %d epoch 모델 저장: %s (%.1f MB) | val %.4f train %.4f, 0~255 변환 상대오차 %.1e"
          % (k, epochs, os.path.abspath(pkl_path), os.path.getsize(pkl_path) / 1e6, row['val_acc'], row['train_acc'], rel_err),
          flush=True)


if __name__ == '__main__':
    quick = sys.argv[-1] == 'quick'
    if sys.argv[1] == 'save':                   # python bn_search.py save <후보 번호 1|2> [quick]
        save(int(sys.argv[2]), quick)
    else:
        {'stage1': stage1, 'stage2': stage2}[sys.argv[1]](quick)
