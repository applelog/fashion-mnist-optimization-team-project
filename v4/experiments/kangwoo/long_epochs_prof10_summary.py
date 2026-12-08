# coding: utf-8
"""
[v4 · 강우] long_epochs_prof10.py 결과 정리: 1 ~ 400 epoch 모델이 교수님 10장에서 몇 개 맞혔나 (seed 0·1·2)
- csv 만 읽음 (학습 · t10k 없음). 10장 점수는 기록용, 모델 선택에 쓰지 않음
- 확인 1: 저장한 pkl 을 교수님 코드 그대로 실행한 점수 (run_logs/long_prof10/professor_code.log) = csv 점수
- 확인 2: 다시 학습한 val ≈ 12-07 밤 기록 (kangwoo_long_exp08_seed<seed>_progress.csv, 그쪽은 1번 더 갱신한 시점이라 아주 조금 다를 수 있음)
실행: v4/experiments/kangwoo 폴더에서  python long_epochs_prof10_summary.py   (코드 확인: ... quick)
결과: 화면에 표, ../../results/kangwoo/kangwoo_long_exp08_prof10.png
"""
import sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, '..'), os.path.join(HERE, '..', '..')):
    if os.path.abspath(p) not in sys.path:
        sys.path.insert(0, os.path.abspath(p))

import csv, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import team_common as S

FINAL_EPOCH = 53
CLASS = ['티셔츠/탑', '바지', '풀오버', '드레스', '코트', '샌들', '셔츠', '스니커즈', '가방', '앵클부츠']
PKL_DIR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'run_logs', 'long_prof10'))
QUICK = 'quick' in sys.argv
pre = 'quick_' if QUICK else ''


def read(name):
    with open(os.path.join(S.RESULT_DIR, 'kangwoo', pre + name), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


runs = {s: read('kangwoo_long_exp08_seed%d_prof10.csv' % s) for s in S.SEEDS}
score = {s: {int(r['epoch']): round(float(r['prof10_acc']) * 10) for r in rows} for s, rows in runs.items()}
wrong = {s: {int(r['epoch']): r['prof10_wrong'] for r in rows} for s, rows in runs.items()}
n = min(len(v) for v in score.values())
print("교수님 10장 채점: seed 별 %s 개 epoch (1 ~ %d epoch 모델)" % ([len(v) for v in score.values()], n))

print("\n맞힌 개수별 epoch 수 (seed 마다 %d개 모델 중)" % n)
for s in S.SEEDS:
    c = np.bincount(list(score[s].values()), minlength=11)
    print("  seed %d: " % s + '  '.join('%d개 %d번' % (k, c[k]) for k in range(10, -1, -1) if c[k]))
allc = np.bincount([v for s in S.SEEDS for v in score[s].values()], minlength=11)
print("  합계  : " + '  '.join('%d개 %d번 (%.0f%%)' % (k, allc[k], 100 * allc[k] / allc.sum()) for k in range(10, -1, -1) if allc[k]))

print("\nepoch | seed 0 / 1 / 2 맞힌 개수 (틀린 번호)")
marks = [1, 10, 20, 30, 40, 50, FINAL_EPOCH, 60, 70, 80, 90, 100, 150, 200, 250, 300, 350, 400]
for e in [e for e in marks if e in score[0]]:
    print("%5d | %s" % (e, ' / '.join('%d (%s)' % (score[s][e], wrong[s][e] or '-') for s in S.SEEDS)))

t = None
tp = os.path.join(PKL_DIR, 'test_data.pkl')
if os.path.exists(tp):              # 번호별 정답 이름 (numpy 배열만 풀도록)
    import pickle

    class NumpyOnly(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('numpy'):
                return super().find_class(module, name)
            raise pickle.UnpicklingError('허용하지 않는 객체: %s.%s' % (module, name))
    with open(tp, 'rb') as f:
        t = NumpyOnly(f).load()['t_test']
print("\n번호별로 틀린 epoch 수 (seed 3개 × %d epoch = %d 모델 중)" % (n, 3 * n))
cnt = np.zeros(10, dtype=int)
for s in S.SEEDS:
    for wl in wrong[s].values():
        for i in wl.split():
            cnt[int(i)] += 1
for i in np.argsort(-cnt):
    if cnt[i]:
        print("  %d번 (%s): %d번 틀림 (%.0f%%)" % (i, CLASS[t[i]] if t is not None else '?', cnt[i], 100 * cnt[i] / (3 * n)))

log = os.path.join(PKL_DIR, 'professor_code.log')
if os.path.exists(log) and not QUICK:
    ok = bad = 0
    for m in re.finditer(r'seed(\d) e(\d+) accuracy: ([\d.]+)', open(log, encoding='utf-8').read()):
        s, e, a = int(m.group(1)), int(m.group(2)), float(m.group(3))
        same = round(a * 10) == score[s][e]
        ok, bad = ok + same, bad + (not same)
        if not same:
            print("  다름: seed %d · %d epoch 교수님 코드 %.1f vs csv %d개" % (s, e, a, score[s][e]))
    print("\n확인 1 — 저장한 pkl 을 교수님 코드 그대로: %d개 같음, %d개 다름" % (ok, bad))

if not QUICK:
    d = []
    for s in S.SEEDS:
        old = {int(r['epoch']): float(r['val_acc']) for r in read('kangwoo_long_exp08_seed%d_progress.csv' % s)}
        d += [abs(float(r['val_acc']) - old[int(r['epoch'])]) for r in runs[s] if int(r['epoch']) in old]
    print("확인 2 — 다시 학습한 val vs 밤 기록: 평균 차이 %.4f, 최대 %.4f (%d개 epoch)" % (np.mean(d), np.max(d), len(d)))

fig, axes = plt.subplots(3, 1, figsize=(9, 5.5), sharex=True)
for ax, s in zip(axes, S.SEEDS):
    ep = sorted(score[s])
    ax.step(ep, [score[s][e] for e in ep], where='mid', color='#2a78d6', linewidth=1.2)
    ax.axvline(FINAL_EPOCH, color='#52514e', linestyle='--', linewidth=1)
    ax.set_ylim(5.5, 10.5)
    ax.set_yticks([6, 7, 8, 9, 10])
    ax.set_ylabel('seed %d' % s)
    ax.grid(alpha=0.3)
axes[0].set_title("Professor's 10 images: number correct per epoch (exp08 settings, dashed = final model 53 epoch)",
                  loc='left', fontsize=10)
axes[-1].set_xlabel('epoch')
S.save_fig('kangwoo_long_exp08_prof10.png', QUICK)
