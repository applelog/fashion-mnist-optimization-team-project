# coding: utf-8
"""
[최종 보고서 그림] 저장된 결과 csv 만 읽어서 README(최종 보고서)에 넣을 그림을 그린다          담당: 팀장
  - 학습은 하지 않는다 (그림 9 만 최종 모델 pkl 로 test 예측을 한 번 한다: 아래 설명)
  - 결과: ../results/report/report_*.png  (+ ../results/final/final_confusion_test.csv)
실행: experiments 폴더에서  python report_figures.py

그림 9 (최종 모델의 클래스별 정확도·혼동 행렬)
  최종 모델을 val 로 확정한 '뒤'에 성능평가로만 계산한다 (이 결과로 설정·모델을 바꾸지 않음).
  ../Competition/network_Team13.pkl 이 있으면 test(t10k) 10,000장으로 다시 계산해 csv 로 남기고,
  pkl 이 없으면(git 에는 pkl 을 안 올림) 저장된 csv 를 읽어서 그린다.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # 저장소 최상위 폴더 (common, data)

import csv, pickle
import numpy as np
import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from data import mnist_reader
import team_common as S

# ===== 그림 공통 스타일 =====
BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#9a9893'   # val = 파랑, train = 주황 (색각 이상에서도 구분되는 2색)
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
def _has_font(name):
    try:
        matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


# 한글 폰트: 윈도우 = 맑은 고딕, 맥 = 애플 SD 고딕 Neo (없으면 글자만 네모로 나오고 그림 내용은 같음)
KFONT = next((n for n in ('Malgun Gothic', 'Apple SD Gothic Neo', 'AppleGothic', 'NanumGothic') if _has_font(n)), 'DejaVu Sans')
plt.rcParams.update({'font.family': KFONT, 'axes.unicode_minus': False, 'font.size': 10, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
OPTS = [('sgd', 'SGD', '강우'), ('momentum', 'Momentum', '유민'), ('adagrad', 'AdaGrad', '한민서'), ('adam', 'Adam', '강우')]
TUNED = {'sgd': 'sgd_confirm.csv', 'momentum': 'momentum_confirm_lr0.01.csv', 'adam': 'adam_confirm.csv'}  # s2_compare 와 같은 파일
CLASSES = ['티셔츠/탑', '바지', '풀오버', '드레스', '코트', '샌들', '셔츠', '스니커즈', '가방', '앵클부츠']


def style(ax, grid_axis='y'):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def rows(filename):
    """csv 를 dict 목록으로 (팀원 csv 처럼 열이 달라도 읽히게 S.read_csv 대신 그대로 읽음)"""
    with open(os.path.join(S.result_dir(filename), filename), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def seeds(*filenames):
    """seed 여러 개 결과 → val/train 평균 ± 표준편차, epoch 별 평균 곡선"""
    rs = [r for name in filenames for r in rows(name)]
    v = np.array([float(r['val_acc']) for r in rs])
    t = np.array([float(r['train_acc']) for r in rs])
    return {'mean': v.mean(), 'std': v.std(ddof=1) if len(v) > 1 else 0.0, 'train': t.mean(),
            'curve': np.mean([S.curve(r['val_curve']) for r in rs], axis=0),
            'tcurve': np.mean([S.curve(r['train_curve']) for r in rs], axis=0)}


def save(fig, name):
    S.save_fig(name)
    plt.close(fig)


# 1. 옵티마이저 4개 공정 비교 ([100]x4, seed 3개 × 20 epoch): 기준값 vs 튜닝 후 ==========
base = {o: seeds('%s_baseline.csv' % o) for o, _, _ in OPTS}
tuned = {o: seeds(f) for o, f in TUNED.items()}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for i, (o, name, who) in enumerate(OPTS):
    b = base[o]
    ax.errorbar(i - 0.13, b['mean'], yerr=b['std'], fmt='o', ms=8, color=BLUE, elinewidth=2, capsize=4,
                label='기준값 (교재 기본 학습률)' if i == 0 else None)
    ax.annotate('%.4f' % b['mean'], (i - 0.13, b['mean']), xytext=(-9, 0), textcoords='offset points',
                ha='right', va='center', color=MUTED, fontsize=9)
    if o in tuned:
        t = tuned[o]
        ax.errorbar(i + 0.13, t['mean'], yerr=t['std'], fmt='s', ms=8, color=ORANGE, elinewidth=2, capsize=4,
                    label='튜닝 후 (수동 → 무작위 2라운드 → seed 3개 확인)' if i == 0 else None)
        ax.annotate('%.4f' % t['mean'], (i + 0.13, t['mean']), xytext=(9, 0), textcoords='offset points',
                    ha='left', va='center', color=INK, fontsize=9)
    else:
        ax.annotate('공통 조건 튜닝\n결과 없음', (i, b['mean'] - b['std']), xytext=(0, -16),
                    textcoords='offset points', ha='center', va='top', color=MUTED, fontsize=8.5)
ax.set_xticks(range(len(OPTS)))
ax.set_xticklabels(['%s\n(%s)' % (name, who) for _, name, who in OPTS])
ax.set_xlim(-0.6, len(OPTS) - 0.4)
ax.set_ylim(0.860, 0.900)
ax.set_ylabel('val 정확도 (seed 3개 평균 ± 표준편차)')
ax.set_title('옵티마이저 4개 공정 비교  (은닉 [100]×4 · 배치 128 · 20 epoch · 같은 데이터 분할)', loc='left', color=INK)
ax.legend(loc='lower right', frameon=False)
style(ax)
fig.tight_layout()
save(fig, 'report_1_optimizers.png')


# 2. 하이퍼파라미터 탐색 과정: 무작위 탐색 1·2라운드 (학습률별 val) ==========
panels = [('SGD (강우)', ['sgd_random_r1.csv', 'sgd_random_r2.csv'], 'lr', 0.115, '5 epoch · [100]×4'),
          ('Momentum (유민)', ['momentum_random_r1.csv', 'momentum_random_r2.csv'], 'lr', 0.01, '5 epoch · [100]×4'),
          ('Adam (강우)', ['adam_random_r1.csv', 'adam_random_r2.csv'], 'lr', 0.000783, '5 epoch · [100]×4'),
          ('AdaGrad (한민서, 자체 조건)', ['minseoHan_04a_random_search_r1.csv', 'minseoHan_04b_random_search_r2.csv'],
           'lr', 0.014164, '10·15 epoch · BN · 드롭아웃 함께 탐색')]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (title, files, key, chosen, cond) in zip(axes, panels):
    shown = []
    for k, (f, color, marker) in enumerate(zip(files, (BLUE, ORANGE), ('o', 's'))):
        rs = [r for r in rows(f) if r.get('optimizer', 'adagrad') in ('sgd', 'momentum', 'adam', 'adagrad')]
        if 'minseoHan' in f:
            rs = [r for r in rs if r['optimizer'] == 'adagrad']      # 한민서 탐색은 adagrad·adam 을 같이 뽑음 → adagrad 만
        x = np.array([float(r[key]) for r in rs]); y = np.array([float(r['val_acc']) for r in rs])
        shown.append((y, x))
        ax.scatter(x, y, s=26, color=color, marker=marker, alpha=0.85, label='%d라운드 (%d회)' % (k + 1, len(rs)))
    allv = np.concatenate([y for y, _ in shown]); alllr = np.concatenate([x for _, x in shown])
    lo = max(np.percentile(allv, 5) - 0.01, 0.80)
    hidden = int((allv < lo).sum())
    ax.set_ylim(lo, allv.max() + 0.006)
    ax.axvline(chosen, color=MUTED, linestyle='--', linewidth=1)
    ax.annotate('채택 lr %g' % chosen, (chosen, allv.max() + 0.004), xytext=(4, 0), textcoords='offset points',
                color=INK, fontsize=8.5, va='center')
    if hidden:
        ax.annotate('범위 밖 %d회\n(lr %.2g 이상: 발산·불안정)' % (hidden, alllr[allv < lo].min()), (0.03, 0.04),
                    xycoords='axes fraction', color=MUTED, fontsize=8)
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: '%g' % x))
    ax.set_xlabel('학습률 (로그 눈금)')
    ax.set_title('%s\n%s' % (title, cond), loc='left', color=INK, fontsize=9.5)
    style(ax)
axes[0].set_ylabel('val 정확도')
axes[0].legend(loc='lower right', frameon=False, fontsize=8)
fig.tight_layout()
save(fig, 'report_2_search.png')


# 3. 과적합 확인: 기준값 4개의 학습 곡선 (실선 val, 점선 train, seed 3개 평균) ==========
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, (o, name, who) in zip(axes, OPTS):
    b = base[o]
    ep = np.arange(len(b['curve']))      # 0 = 학습 전, 1 부터가 epoch
    ax.plot(ep[1:], b['curve'][1:], color=BLUE, linewidth=2, label='val')
    ax.plot(ep[1:], b['tcurve'][1:], color=ORANGE, linewidth=2, linestyle='--', label='train')
    peak = int(np.argmax(b['curve']))
    ax.scatter([peak], [b['curve'][peak]], s=40, color=BLUE, zorder=3)
    ax.annotate('val 최고 %.4f\n(%d epoch)' % (b['curve'][peak], peak), (peak, b['curve'][peak]),
                xytext=(0, -30), textcoords='offset points', ha='center', color=INK, fontsize=8)
    ax.annotate('차이 %.1f%%p' % ((b['tcurve'][-1] - b['curve'][-1]) * 100), (ep[-1], b['tcurve'][-1]),
                xytext=(-2, 6), textcoords='offset points', ha='right', color=MUTED, fontsize=8.5)
    ax.set_title('%s (기준값, lr %g)' % (name, float(rows('%s_baseline.csv' % o)[0]['lr'])), loc='left', color=INK, fontsize=10)
    ax.set_xlabel('epoch')
    ax.set_xlim(1, ep[-1] + 0.5)
    ax.set_ylim(0.78, 0.96)
    style(ax)
axes[0].set_ylabel('정확도 (seed 3개 평균)')
axes[0].legend(loc='upper left', frameon=False)
fig.tight_layout()
save(fig, 'report_3_overfit_baselines.png')


# 4. 구조 결정: 층 수 · 뉴런 수 (s1_structure, seed 0, 10 epoch) ==========
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
for ax, f, title in zip(axes, ['structure_depth.csv', 'structure_width.csv'],
                        ['층 수 (뉴런 100개씩)', '뉴런 수 (은닉층 4개)']):
    rs = rows(f)
    hiddens = list(dict.fromkeys(r['hidden'] for r in rs))
    short = lambda h: '%d×%d' % (h[0], len(h)) if len(set(h)) == 1 else '-'.join(map(str, h))
    labels = ['%d층\n%s' % (len(eval(h)) + 1, short(eval(h))) for h in hiddens]
    for opt, color, marker in (('sgd', BLUE, 'o'), ('adam', ORANGE, 's')):
        y = [float(next(r['val_acc'] for r in rs if r['hidden'] == h and r['optimizer'] == opt)) for h in hiddens]
        ax.plot(range(len(hiddens)), y, color=color, marker=marker, linewidth=2, label=opt.upper() if opt == 'sgd' else 'Adam')
    mean = [np.mean([float(r['val_acc']) for r in rs if r['hidden'] == h]) for h in hiddens]
    best = int(np.argmax(mean))
    ax.plot(range(len(hiddens)), mean, color=GRAY, marker='D', ms=5, linewidth=1.5, linestyle='--', label='평균 (선택 기준)')
    last = best == len(hiddens) - 1
    ax.annotate('평균 최고 %.4f' % mean[best], (best, mean[best]), xytext=(-10 if last else 10, -18),
                textcoords='offset points', ha='right' if last else 'left', color=INK, fontsize=8.5)
    ax.set_xticks(range(len(hiddens)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_title(title, loc='left', color=INK)
    style(ax)
axes[0].set_ylabel('val 정확도 (seed 0, 10 epoch)')
axes[0].legend(loc='lower right', frameon=False)
fig.tight_layout()
save(fig, 'report_4_structure.png')


# 5. Adam 끌어올리기 경로 (seed 3개 평균 ± 표준편차): 채택(파랑 선) / 시도했지만 탈락(회색) ==========
path = [('기준값\n[100]×4\nlr 0.001', ['adam_baseline.csv'], []),
        ('튜닝\n[100]×4\nlr 7.8e-4', ['adam_confirm.csv'], []),
        ('넓은 구조\n[512,256,\n128,64]', ['adam_wide_confirm.csv'], ['adam_wide_confirm_wd1.6e-4.csv']),
        ('3라운드\n범위 좁힘\nlr 3.9e-4', ['adam_wide_r3_confirm.csv'], []),
        ('2차 반복\n[512,256,\n128]', ['adam_wide_it2_h3_confirm.csv'],
         ['adam_wide_it2_ep30_confirm.csv', 'adam_wide_it2_h512x2_confirm.csv']),
        ('3차 반복\n[1024,512,\n256]', ['adam_wide_it3_h1024-512-256_confirm.csv'],
         ['adam_wide_it3_h512-256_confirm.csv', 'adam_wide_r4h3_confirm.csv', 'adam_wide_init_xavier_confirm.csv']),
        ('+ 드롭아웃 0.3\n30 epoch\n(최종 설정)', ['adam_wide_reg_do0.3_ep30_seed%d.csv' % k for k in (0, 1, 2)],
         [])]
fig, ax = plt.subplots(figsize=(10, 4.6))
means = []
for i, (label, files, tried) in enumerate(path):
    p = seeds(*files)
    means.append(p['mean'])
    for j, f in enumerate(tried):
        q = seeds(f)
        ax.errorbar(i + 0.18 + 0.1 * j, q['mean'], yerr=q['std'], fmt='o', ms=6, mfc='white', color=GRAY,
                    elinewidth=1.2, capsize=3, label='시도했지만 탈락' if (i, j) == (2, 0) else None)
    ax.errorbar(i, p['mean'], yerr=p['std'], fmt='o', ms=8, color=BLUE, elinewidth=2, capsize=4,
                label='채택한 단계' if i == 0 else None)
    ax.annotate('%.4f' % p['mean'], (i, p['mean'] + p['std']), xytext=(0, 6), textcoords='offset points',
                ha='center', color=INK, fontsize=9)
ax.plot(range(len(path)), means, color=BLUE, linewidth=2, alpha=0.35)
ax.axhline(0.90, color=MUTED, linewidth=1, linestyle=':')
ax.annotate('90%', (len(path) - 0.55, 0.90), xytext=(0, 3), textcoords='offset points', color=MUTED, fontsize=8)
ax.set_xticks(range(len(path)))
ax.set_xticklabels([p[0] for p in path], fontsize=8.5)
ax.set_xlim(-0.5, len(path) - 0.3)
ax.set_ylim(0.880, 0.907)
ax.set_ylabel('val 정확도 (seed 3개 평균 ± 표준편차)')
ax.set_title('Adam 성능 끌어올리기 경로  (한 번에 하나씩 바꿈 · 판단은 val 로만)', loc='left', color=INK)
ax.legend(loc='upper left', frameon=False)
style(ax)
fig.tight_layout()
save(fig, 'report_5_adam_path.png')


# 6. ②③④ 초깃값 · 배치 정규화 · 드롭아웃을 하나씩 켰을 때 ([1024,512,256], Adam, seed 0, 20 epoch) ==========
cases = [('He\n(기준)', [r for r in rows('adam_wide_it3_h1024-512-256_confirm.csv') if r['seed'] == '0'][0])]
for f in ('adam_wide_reg_manual_p1.csv', 'adam_wide_reg_manual_p2.csv', 'adam_wide_reg_manual_p3.csv'):
    for r in rows(f):
        bn, do = r['use_batchnorm'] == 'True', float(r['dropout_ratio'])
        name = ('Xavier' if r['weight_init'] == 'xavier' else
                'BN' if bn and do == 0 else '드롭아웃 %.1f' % do if not bn else 'BN+드롭아웃\n%.1f' % do)
        cases.append((name, r))
vals = [float(r['val_acc']) for _, r in cases]
trains = [float(r['train_acc']) for _, r in cases]
fig, ax = plt.subplots(figsize=(9.5, 4.4))
for i in range(len(cases)):
    ax.plot([i, i], [vals[i], trains[i]], color=GRID, linewidth=2, zorder=1)
ax.scatter(range(len(cases)), trains, s=64, color=ORANGE, marker='s', label='train', zorder=3)
ax.scatter(range(len(cases)), vals, s=64, color=BLUE, label='val', zorder=3)
for i in range(len(cases)):
    ax.annotate('%.4f' % vals[i], (i, vals[i]), xytext=(0, -15), textcoords='offset points', ha='center', color=INK, fontsize=8.5)
    ax.annotate('차이 %.1f%%p' % ((trains[i] - vals[i]) * 100), (i, trains[i]), xytext=(0, 7),
                textcoords='offset points', ha='center', color=MUTED, fontsize=8)
ax.set_xticks(range(len(cases)))
ax.set_xticklabels([c[0] for c in cases], fontsize=8.5)
ax.set_ylim(0.875, 0.99)
ax.set_ylabel('정확도 (seed 0, 20 epoch)')
ax.set_title('② 초깃값 · ③ 배치 정규화 · ④ 드롭아웃을 하나씩 바꿨을 때  ([1024, 512, 256], Adam)', loc='left', color=INK)
ax.legend(loc='upper right', frameon=False)
style(ax)
fig.tight_layout()
save(fig, 'report_6_regularization.png')


# 7. 과적합 억제: 드롭아웃 유무 30 epoch 학습 곡선 (seed 3개 평균) ==========
none = seeds(*['adam_wide_reg_none_ep30_seed%d.csv' % k for k in (0, 1, 2)])
do3 = seeds(*['adam_wide_reg_do0.3_ep30_seed%d.csv' % k for k in (0, 1, 2)])
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ep = np.arange(len(none['curve']))
for d, lab, ls_val, dy in ((none, '드롭아웃 없음', ':', -11), (do3, '드롭아웃 0.3', '-', 4)):
    ax.plot(ep[1:], d['curve'][1:], color=BLUE, linewidth=2, linestyle=ls_val, label='%s · val' % lab)
    ax.plot(ep[1:], d['tcurve'][1:], color=ORANGE, linewidth=2, linestyle=ls_val, label='%s · train' % lab)
    ax.annotate('val %.4f' % d['curve'][-1], (ep[-1], d['curve'][-1]), xytext=(5, dy), textcoords='offset points',
                color=INK, fontsize=8.5)
    ax.annotate('train %.4f' % d['tcurve'][-1], (ep[-1], d['tcurve'][-1]), xytext=(5, -3),
                textcoords='offset points', color=MUTED, fontsize=8.5)
ax.axvline(27, color=GRAY, linewidth=1, linestyle='--')
ax.annotate('최종 모델 27 epoch', (27, 0.86), xytext=(-4, 0), textcoords='offset points', ha='right', color=MUTED, fontsize=8)
ax.set_xlim(1, ep[-1] + 4.5)
ax.set_ylim(0.85, 0.985)
ax.set_xlabel('epoch')
ax.set_ylabel('정확도 (seed 3개 평균)')
ax.set_title('④ 드롭아웃의 과적합 억제  ([1024, 512, 256], Adam, 30 epoch)', loc='left', color=INK)
ax.legend(loc='upper left', frameon=False, fontsize=8.5, ncol=2)
style(ax)
fig.tight_layout()
save(fig, 'report_7_dropout_curves.png')


# 8. 테스트 평가: 후보 9개의 val 과 test(t10k) ==========
cand = rows('final_candidates.csv')
v = np.array([float(r['val_acc']) for r in cand]); t = np.array([float(r['test_acc']) for r in cand])
rank = lambda a: np.argsort(np.argsort(-a))
rho = np.corrcoef(rank(v), rank(t))[0, 1]          # 스피어만 순위 상관 = 순위끼리의 상관계수
fig, ax = plt.subplots(figsize=(7.5, 5))
lim = (0.855, 0.907)
ax.plot(lim, lim, color=GRID, linewidth=1.5, zorder=1)
ax.annotate('val = test', (0.900, 0.900), xytext=(-4, 4), textcoords='offset points', ha='right', color=MUTED, fontsize=8)
for r, vi, ti in zip(cand, v, t):
    final = r['candidate'] == 'B6'
    ax.scatter(vi, ti, s=70 if final else 46, color=ORANGE if final else BLUE, marker='s' if final else 'o', zorder=3)
    dx, dy, ha = {'C1': (0, 7, 'center'), 'C2': (-7, 5, 'right')}.get(r['candidate'], (6, -3, 'left'))
    ax.annotate(r['candidate'] + (' (최종)' if final else ''), (vi, ti), xytext=(dx, dy), textcoords='offset points',
                ha=ha, color=INK, fontsize=8.5)
ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xlabel('val 정확도 (seed 0, 선택 기준)')
ax.set_ylabel('test 정확도 (t10k 10,000장, 기록만)')
ax.set_title('후보 9개: val 이 높으면 test 도 높았다  (순위 상관 %.2f, 평균 차이 %.2f%%p)'
             % (rho, (v - t).mean() * 100), loc='left', color=INK, fontsize=10)
style(ax, 'both')
fig.tight_layout()
save(fig, 'report_8_val_vs_test.png')


# 9. 최종 모델 성능평가: 클래스별 정확도 + 혼동 행렬 (test 10,000장, 최종 확정 뒤 1회) ==========
conf_name = 'final_confusion_test.csv'
pkl_path = os.path.join(S.HERE, '..', 'Competition', 'network_Team13.pkl')
if os.path.exists(pkl_path):
    with open(pkl_path, 'rb') as f:
        network = pickle.load(f)
    x_test, t_test = mnist_reader.load_mnist(S.DATA_DIR, kind='t10k')     # 0~255 원본 (pkl 은 W1/255 변환됨)
    pred = np.argmax(network.predict(x_test), axis=1)
    conf = np.zeros((10, 10), dtype=int)
    np.add.at(conf, (t_test, pred), 1)
    expected = float(rows('final.csv')[0]['test_acc'])
    assert abs(np.trace(conf) / conf.sum() - expected) < 1e-4, "final.csv 의 test 정확도와 다름 → pkl 확인"
    S.save_csv(conf_name, [dict(true=CLASSES[i], **{CLASSES[j]: int(conf[i, j]) for j in range(10)}) for i in range(10)])
else:
    print("pkl 없음 → 저장된 %s 로 그림만 그림" % conf_name)
    conf = np.array([[int(r[c]) for c in CLASSES] for r in rows(conf_name)])
per_class = conf.diagonal() / conf.sum(axis=1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={'width_ratios': [1, 1.25]})
order = np.argsort(per_class)
ax1.barh(range(10), per_class[order], color=BLUE, height=0.6)
for k, i in enumerate(order):
    ax1.annotate('%.1f%%' % (per_class[i] * 100), (per_class[i], k), xytext=(4, 0), textcoords='offset points',
                 va='center', color=INK, fontsize=8.5)
ax1.set_yticks(range(10)); ax1.set_yticklabels([CLASSES[i] for i in order])
ax1.set_xlim(0.5, 1.04)
ax1.set_xlabel('클래스별 정확도 (각 1,000장)')
ax1.set_title('최종 모델 클래스별 정확도  (전체 %.2f%%)' % (np.trace(conf) / conf.sum() * 100), loc='left', color=INK)
style(ax1, 'x')
off = conf.astype(float)
np.fill_diagonal(off, np.nan)                       # 대각선(정답)은 빼고 '헷갈린 개수'만 색으로
im = ax2.imshow(off, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f5f9fe', '#2a78d6', '#0d366b']))
for i in range(10):
    for j in range(10):
        if i != j and conf[i, j] >= 15:
            ax2.text(j, i, conf[i, j], ha='center', va='center', fontsize=7.5,
                     color='white' if conf[i, j] > np.nanmax(off) * 0.5 else INK)
ax2.set_xticks(range(10)); ax2.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=8)
ax2.set_yticks(range(10)); ax2.set_yticklabels(CLASSES, fontsize=8)
ax2.set_xlabel('모델이 고른 답'); ax2.set_ylabel('정답')
ax2.set_title('어떤 옷을 어떤 옷으로 헷갈렸나  (대각선 제외, 15장 이상만 숫자)', loc='left', color=INK, fontsize=10)
fig.colorbar(im, ax=ax2, fraction=0.04, label='틀린 장수')
fig.tight_layout()
save(fig, 'report_9_final_classes.png')
print("보고서 그림 저장 완료 → results/report/")
