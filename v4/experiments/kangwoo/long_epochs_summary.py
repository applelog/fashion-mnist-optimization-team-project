# coding: utf-8
"""
[v4 · 강우] long_epochs_exp08.py 의 진행 csv (seed 0·1·2) 를 읽어 epoch 별 val 평균 ± 표준편차를 정리하고 그림으로
- 세 seed 가 모두 기록한 epoch 까지만 평균을 낸다. 학습 · test 평가 없음 (csv 만 읽음)
실행: v4/experiments/kangwoo 폴더에서  python long_epochs_summary.py   (코드 확인: ... quick → quick_ 파일)
결과: ../../results/kangwoo/kangwoo_long_exp08.png (그림), 화면에 표
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import team_common as S

FINAL_EPOCH = 53                    # 최종 모델(exp08) 의 epoch
QUICK = 'quick' in sys.argv
pre = 'quick_' if QUICK else ''

curves = []
for seed in S.SEEDS:
    path = os.path.join(S.RESULT_DIR, 'kangwoo', pre + 'kangwoo_long_exp08_seed%d_progress.csv' % seed)
    with open(path, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    curves.append(([float(r['val_acc']) for r in rows], [float(r['train_acc']) for r in rows]))
n = min(len(v) for v, _ in curves)
v = np.array([c[0][:n] for c in curves])
t = np.array([c[1][:n] for c in curves])
m, sd, tm = v.mean(axis=0), v.std(axis=0, ddof=1), t.mean(axis=0)
best = int(np.argmax(m[1:])) + 1
print("세 seed 공통 기록: 0 ~ %d epoch (seed 별 %s epoch 까지)" % (n - 1, [len(c[0]) - 1 for c in curves]))
print("평균 곡선 최고: %d epoch val %.4f ± %.4f (train − val %.1f%%p)" % (best, m[best], sd[best], (tm[best] - m[best]) * 100))
print("epoch | val 평균 ± 표준편차 | seed 0 / 1 / 2 | train − val")
marks = [10, 20, 30, 40, 50, FINAL_EPOCH, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400]
for e in [e for e in marks if e < n] + ([n - 1] if n - 1 not in marks else []):
    print("%5d | %.4f ± %.4f | %s | %.1f%%p" % (e, m[e], sd[e], ' / '.join('%.4f' % x for x in v[:, e]), (tm[e] - m[e]) * 100))
w = 10                              # epoch 하나하나는 흔들리므로 10 epoch 이동 평균도 같이
if n > w:
    smooth = np.convolve(m, np.ones(w) / w, mode='valid')
    k = int(np.argmax(smooth))
    print("10 epoch 이동 평균 최고: %d~%d epoch 평균 %.4f" % (k, k + w - 1, smooth[k]))

ep = np.arange(n)
plt.figure(figsize=(9, 4.5))
plt.fill_between(ep[1:], (m - sd)[1:], (m + sd)[1:], color='#2a78d6', alpha=0.2, linewidth=0)
plt.plot(ep[1:], m[1:], color='#2a78d6', linewidth=1.5, label='val (seed 3 mean ± std)')
plt.plot(ep[1:], tm[1:], color='#eb6834', linewidth=1.5, label='train (seed 3 mean)')
if FINAL_EPOCH < n:
    plt.axvline(FINAL_EPOCH, color='#52514e', linestyle='--', linewidth=1)
    plt.annotate('final model: %d epoch\nval %.4f' % (FINAL_EPOCH, m[FINAL_EPOCH]), (FINAL_EPOCH, 0.86),
                 xytext=(4, 0), textcoords='offset points', fontsize=8, color='#52514e')
plt.ylim(0.85, 1.0)
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.title('exp08 settings, longer training (seed 0,1,2) — best mean val: %d epoch %.4f' % (best, m[best]), loc='left', fontsize=10)
plt.legend(loc='lower right', frameon=False)
plt.grid(alpha=0.3)
S.save_fig('kangwoo_long_exp08.png', QUICK)
