# coding: utf-8
"""
v4 보고서(저장소 최상위 README.md) 그림 4장
  1) report_v4_1_path.png           : v3 최종(B6) → exp06 → exp07 → exp08 val (seed 3개) 와 test (기록만)
  2) report_v4_2_curves.png         : v3 B6 vs exp08 학습 곡선 (seed 3개 평균, train / val)
  3) report_v4_3_errors.png         : 최종 모델(exp08)의 클래스별 정확도 (v3 B6 와 비교) + 혼동 행렬
  4) report_v4_4_error_examples.png : 가장 많이 헷갈린 4쌍의 실제 이미지 (test 순서대로 앞 8장, 골라내지 않음)
1 · 2 는 저장된 csv 만 읽는다 (학습 · test 평가 없음).
3 · 4 는 최종 모델을 확정한 **뒤** 성능평가로만 test(t10k) 10,000장을 1회 계산한다 (v3 그림 9 와 같은 방식, 결과로 아무것도 바꾸지 않음).
  ../Competition/network_Team13.pkl 이 있으면 계산해 csv 로 저장, 없으면 저장된 csv 로 그림만 그린다.
실행: v4/experiments 폴더에서  python report_figures_v4.py   → ../results/report/
v3 B6 값은 ../../v3/results/ 의 csv 에서 읽는다 (v3 는 수정하지 않음)
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # v4 폴더 (common, data)

import csv, pickle
import numpy as np
import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
import team_common as S
from data import mnist_reader

HERE = os.path.dirname(os.path.abspath(__file__))
V3_RESULTS = os.path.join(HERE, '..', '..', 'v3', 'results')
V4_RESULTS = os.path.join(HERE, '..', 'results')

# ===== 그림 공통 스타일 (v3 report_figures.py 와 같음) =====
BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#9a9893'   # val = 파랑, train/test = 주황
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def _has_font(name):
    try:
        matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


KFONT = next((n for n in ('Malgun Gothic', 'Apple SD Gothic Neo', 'AppleGothic', 'NanumGothic') if _has_font(n)), 'DejaVu Sans')
plt.rcParams.update({'font.family': KFONT, 'axes.unicode_minus': False, 'font.size': 10, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})


def style(ax, grid_axis='y'):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def read(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def seed_stats(rs, epoch):
    """seed 여러 개의 곡선 → epoch 에서의 val 평균 ± 표준편차(ddof 1), 평균 곡선"""
    v = np.array([S.curve(r['val_curve']) for r in rs])
    t = np.array([S.curve(r['train_curve']) for r in rs])
    return {'mean': v[:, epoch].mean(), 'std': v[:, epoch].std(ddof=1), 'train': t[:, epoch].mean(),
            'curve': v.mean(axis=0), 'tcurve': t.mean(axis=0)}


def v4_rows(name):
    return read(os.path.join(V4_RESULTS, 'minseoHan', name))


# ===== 데이터 =====
b6_rows = [read(os.path.join(V3_RESULTS, 'adam', 'adam_wide_reg_do0.3_ep30_seed%d.csv' % k))[0] for k in (0, 1, 2)]
b6 = seed_stats(b6_rows, 30)                          # v3 보고서 값 (30 epoch 확인) 0.9006 ± 0.0008
b6_test = float(read(os.path.join(V3_RESULTS, 'final', 'final.csv'))[0]['test_acc'])

STEPS = [  # (이름, confirm csv, 채택 후보 stage, 확인 epoch, final csv)
    ('exp06', 'minseoHan_06_stage3_confirm.csv', 'stage3_cand2', 32, 'minseoHan_06_final.csv'),
    ('exp07', 'minseoHan_07_stage3_confirm.csv', 'exp07_stage3_cand1', 42, 'minseoHan_07_final.csv'),
    ('exp08', 'minseoHan_08_stage2_confirm.csv', 'exp08_stage2_cand2', 53, 'minseoHan_08_final.csv'),
]
points = [('v3 최종 (B6)\n[1024, 512, 256]\n30 epoch', b6, b6_test)]
for name, conf, stage, ep, final in STEPS:
    rs = [r for r in v4_rows(conf) if r['stage'] == stage]
    assert len(rs) == 3, (name, len(rs))
    st = seed_stats(rs, ep)
    test = float(v4_rows(final)[0]['test_acc'])
    points.append(('%s\n%s\n%d epoch' % (name, rs[0]['hidden'], ep), st, test))
    if name == 'exp08':
        e8 = st

for lab, st, test in points:
    print('%-28s val %.4f ± %.4f  train %.4f  test %.4f' % (lab.replace('\n', ' '), st['mean'], st['std'], st['train'], test))


# 1. val 경로 (seed 3개) + test (기록만) ==========
fig, ax = plt.subplots(figsize=(8.5, 4.3))
x = np.arange(len(points))
for i, (lab, st, test) in enumerate(points):
    ax.errorbar(i - 0.1, st['mean'], yerr=st['std'], fmt='o', ms=8, color=BLUE, elinewidth=2, capsize=4,
                label='val (seed 3개 평균 ± 표준편차)' if i == 0 else None)
    ax.annotate('%.4f' % st['mean'], (i - 0.1, st['mean']), xytext=(-9, 0), textcoords='offset points',
                ha='right', va='center', color=INK, fontsize=9)
    ax.plot(i + 0.1, test, 's', ms=7, markerfacecolor='white', markeredgecolor=ORANGE, markeredgewidth=2,
            label='test 1회 (기록만, 선택에 안 씀)' if i == 0 else None)
    ax.annotate('%.4f' % test, (i + 0.1, test), xytext=(9, 0), textcoords='offset points',
                ha='left', va='center', color=MUTED, fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([p[0] for p in points], fontsize=8.5)
ax.set_xlim(-0.6, len(points) - 0.4)
ax.set_ylim(0.888, 0.912)
ax.set_ylabel('정확도')
ax.set_title('v4: 같은 기법(Adam · He · 드롭아웃, BN 없음)에서 파라미터만 조정  (분할 seed 0 · val 12,000장)',
             loc='left', color=INK, fontsize=10)
ax.legend(loc='upper left', frameon=False, fontsize=8.5)
style(ax)
fig.tight_layout()
S.save_fig('report_v4_1_path.png')
plt.close(fig)


# 2. 학습 곡선: v3 B6 vs exp08 (seed 3개 평균) ==========
fig, ax = plt.subplots(figsize=(8.5, 4.3))
for st, lab, ls_, end in ((b6, 'v3 B6', ':', 27), (e8, 'v4 exp08', '-', 53)):
    ep = np.arange(len(st['curve']))
    ax.plot(ep[1:], st['curve'][1:], color=BLUE, linewidth=2, linestyle=ls_, label='%s · val' % lab)
    ax.plot(ep[1:], st['tcurve'][1:], color=ORANGE, linewidth=2, linestyle=ls_, label='%s · train' % lab)
    ax.axvline(end, color=GRAY, linewidth=1, linestyle='--')
    ax.annotate('%s 최종 %d epoch\nval %.4f · train %.4f' % (lab, end, st['curve'][end], st['tcurve'][end]),
                (end, 0.858), xytext=(-4, 0), textcoords='offset points', ha='right', color=MUTED, fontsize=8)
ax.set_xlim(1, 56)
ax.set_ylim(0.85, 0.985)
ax.set_xlabel('epoch')
ax.set_ylabel('정확도 (seed 3개 평균)')
ax.set_title('학습 곡선: 학습률을 낮추고 오래 학습 (v3 B6 30 epoch vs v4 exp08 55 epoch)', loc='left', color=INK)
ax.legend(loc='upper left', frameon=False, fontsize=8.5, ncol=2)
style(ax)
fig.tight_layout()
S.save_fig('report_v4_2_curves.png')
plt.close(fig)


# 3 · 4. 최종 모델(exp08)은 무엇을 틀리나 (test 10,000장, 최종 확정 뒤 성능평가로만) ==========
CLASSES = ['티셔츠/탑', '바지', '풀오버', '드레스', '코트', '샌들', '셔츠', '스니커즈', '가방', '앵클부츠']
REPORT_DIR = os.path.join(V4_RESULTS, 'report')
pkl_path = os.path.join(HERE, '..', 'Competition', 'network_Team13.pkl')
x_test, t_test = mnist_reader.load_mnist(S.DATA_DIR, kind='t10k')    # 0~255 원본 (pkl 은 W1/255 변환됨)


class SafeUnpickler(pickle.Unpickler):
    """받은 pkl 은 교재 common · numpy 객체만 풀도록 (그 밖의 코드는 실행되지 않게)"""
    def find_class(self, module, name):
        if module.startswith(('common.', 'numpy')) or (module, name) == ('collections', 'OrderedDict'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError('허용하지 않는 객체: %s.%s' % (module, name))


if os.path.exists(pkl_path):
    with open(pkl_path, 'rb') as f:
        network = SafeUnpickler(f).load()
    pred = np.argmax(network.predict(x_test), axis=1)
    assert abs((pred == t_test).mean() - points[-1][2]) < 1e-4, "minseoHan_08_final.csv 의 test 정확도와 다름 → pkl 확인"
    conf = np.zeros((10, 10), dtype=int)
    np.add.at(conf, (t_test, pred), 1)
    S.save_csv('report_v4_confusion_test.csv',
               [dict(true=CLASSES[i], **{CLASSES[j]: int(conf[i, j]) for j in range(10)}) for i in range(10)])
    S.save_csv('report_v4_wrong_test.csv', [{'index': k, 'true': int(t_test[k]), 'pred': int(pred[k]),
                                             'true_name': CLASSES[t_test[k]], 'pred_name': CLASSES[pred[k]]}
                                            for k in np.flatnonzero(pred != t_test)])
else:
    print("pkl 없음 → 저장된 report_v4_*_test.csv 로 그림만 그림")


def read_conf(path):
    return np.array([[int(r[c]) for c in CLASSES] for r in read(path)])


conf = read_conf(os.path.join(REPORT_DIR, 'report_v4_confusion_test.csv'))
conf3 = read_conf(os.path.join(V3_RESULTS, 'final', 'final_confusion_test.csv'))
wrong = read(os.path.join(REPORT_DIR, 'report_v4_wrong_test.csv'))
acc4, acc3 = conf.diagonal() / conf.sum(axis=1), conf3.diagonal() / conf3.sum(axis=1)

# 3. 클래스별 정확도 (v3 B6 와 비교) + 혼동 행렬 ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={'width_ratios': [1, 1.25]})
order = np.argsort(acc4)
ax1.barh(range(10), acc4[order], color=BLUE, height=0.6, label='v4 최종 (exp08)')
ax1.plot(acc3[order], range(10), '|', color=INK, ms=16, mew=2, label='v3 최종 (B6)')
for k, i in enumerate(order):   # 숫자는 막대 · 세로선과 떨어진 오른쪽 한 칸에 (세로선 옆 숫자가 v3 값으로 읽히지 않게)
    ax1.text(1.0, k, '  v4 %.1f%%  ·  v3 %.1f%%' % (acc4[i] * 100, acc3[i] * 100), va='center', color=INK, fontsize=8.5)
ax1.set_yticks(range(10))
ax1.set_yticklabels([CLASSES[i] for i in order])
ax1.set_xlim(0.5, 1.2)
ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax1.set_xlabel('클래스별 정확도 (각 1,000장)')
ax1.set_title('v4 최종 모델 클래스별 정확도  (전체 %.2f%%)' % (np.trace(conf) / conf.sum() * 100), loc='left', color=INK)
ax1.legend(loc='upper center', bbox_to_anchor=(0.45, -0.12), ncol=2, frameon=False, fontsize=8.5)
style(ax1, 'x')
off = conf.astype(float)
np.fill_diagonal(off, np.nan)                       # 대각선(정답)은 빼고 '헷갈린 개수'만 색으로
im = ax2.imshow(off, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f5f9fe', BLUE, '#0d366b']))
for i in range(10):
    for j in range(10):
        if i != j and conf[i, j] >= 15:
            ax2.text(j, i, conf[i, j], ha='center', va='center', fontsize=7.5,
                     color='white' if conf[i, j] > np.nanmax(off) * 0.5 else INK)
ax2.set_xticks(range(10))
ax2.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=8)
ax2.set_yticks(range(10))
ax2.set_yticklabels(CLASSES, fontsize=8)
ax2.set_xlabel('모델이 고른 답')
ax2.set_ylabel('정답')
ax2.set_title('어떤 옷을 어떤 옷으로 헷갈렸나  (대각선 제외, 15장 이상만 숫자)', loc='left', color=INK, fontsize=10)
fig.colorbar(im, ax=ax2, fraction=0.04, label='틀린 장수')
fig.tight_layout()
S.save_fig('report_v4_3_errors.png')
plt.close(fig)

# 4. 가장 많이 헷갈린 4쌍의 실제 이미지 (test 순서대로 앞 8장) ==========
pairs = sorted(((conf[i, j], i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:4]
fig, axes = plt.subplots(len(pairs), 8, figsize=(10, 5.6))
for row, (n, i, j) in enumerate(pairs):
    idx = [int(r['index']) for r in wrong if int(r['true']) == i and int(r['pred']) == j][:8]
    for col, ax in enumerate(axes[row]):
        ax.imshow(x_test[idx[col]].reshape(28, 28), cmap='gray_r')
        ax.set_xticks([])
        ax.set_yticks([])
    axes[row, 0].set_ylabel('%s → %s\n%d장' % (CLASSES[i], CLASSES[j], n), rotation=0, ha='right', va='center',
                            color=INK, fontsize=9.5, labelpad=10)
    print('헷갈림 %d위: %s → %s %d장' % (row + 1, CLASSES[i], CLASSES[j], n))
fig.suptitle('가장 많이 헷갈린 4쌍 (정답 → 모델이 고른 답) — test 에서 순서대로 앞 8장, 골라내지 않음',
             x=0.02, ha='left', color=INK, fontsize=10)
fig.tight_layout()
S.save_fig('report_v4_4_error_examples.png')
plt.close(fig)
