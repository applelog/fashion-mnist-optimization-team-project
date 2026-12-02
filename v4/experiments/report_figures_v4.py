# coding: utf-8
"""
v4 보고서(저장소 최상위 README.md) 그림 2장 — 저장된 csv 만 읽어서 그린다 (학습 · test 평가 없음)
  1) report_v4_1_path.png   : v3 최종(B6) → exp06 → exp07 → exp08 val (seed 3개) 와 test (기록만)
  2) report_v4_2_curves.png : v3 B6 vs exp08 학습 곡선 (seed 3개 평균, train / val)
실행: v4/experiments 폴더에서  python report_figures_v4.py   → ../results/report/
v3 B6 값은 ../../v3/results/ 의 csv 에서 읽는다 (v3 는 수정하지 않음)
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # v4 폴더 (common, data)

import csv
import numpy as np
import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
import team_common as S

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
