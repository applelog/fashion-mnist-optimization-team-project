# coding: utf-8
"""
Animated figures for the top-level README (English labels).
  docs/assets/accuracy_journey.gif   validation accuracy, milestone by milestone (v3 -> v4)
  docs/assets/train_vs_val_400.gif   exp08 settings trained to 400 epochs: train keeps rising, val plateaus
  docs/assets/en/*.png               English-label copies of the v3/v4 report figures used in README.md
Run from the repo root:  python docs/make_readme_figures.py [gif|png|all]   (numpy + matplotlib + pillow, ~1 min)
Reads stored csv files only: no training and no model evaluation. error_examples.png displays t10k images
listed in v4/results/report/report_v4_wrong_test.csv (the evaluation was done once, after the model was final).
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'assets')
BLUE, ORANGE, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1f1f1f', '#6b6a66', '#e6e5e1'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False})

# ---------------------------------------------------------------- 1. accuracy journey
# val accuracy = mean of seeds 0,1,2 on the same 12,000-image split (split seed 0).
# sources: v3/results/compare/compare_optimizers.csv, v3/README.md §7-1, v4/개발일지.md (exp06-08)
JOURNEY = [  # (label, val, what changed)
    ('SGD\nbaseline', 0.8679, 'assignment-4 setup: [100]x4, SGD lr 0.01'),
    ('Adam\nbaseline', 0.8885, 'same net, Adam lr 0.001'),
    ('Adam\ntuned', 0.8904, 'random search: lr 7.8e-4 (4 optimizers within 0.55%p)'),
    ('wider', 0.8924, '[512, 256, 128, 64]'),
    ('search\nround 3', 0.8970, 'narrowed search: lr 3.9e-4, wd 3.2e-5'),
    ('3 layers', 0.8983, '[512, 256, 128]'),
    ('1024\nfirst', 0.9006, '[1024, 512, 256]  - first 3-seed mean above 90%'),
    ('+dropout\n(B6)', 0.9006, 'dropout 0.3: same mean, spread 0.0018 -> 0.0008'),
    ('exp06', 0.9014, 'v4: [1024, 512, 128], lr 3.95e-4, 32 epochs'),
    ('exp07', 0.9042, 'lr 2.50e-4, 42 epochs'),
    ('exp08\n(final)', 0.9064, 'lr 1.93e-4, 53 epochs  - submitted model'),
]


def journey():
    n = len(JOURNEY)
    x = np.arange(n)
    y = np.array([v for _, v, _ in JOURNEY])
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=90)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.17)
    hold, step = 18, 5                          # frames to hold at the end, frames per milestone

    def draw(f):
        ax.clear()
        k = min(f // step, n - 1)               # last milestone shown
        ax.axvline(7.5, color=MUTED, ls='--', lw=1)   # v3 | v4 (light shading is lost in the GIF palette)
        ax.text(3.5, 0.9105, 'v3  (midterm, 4 optimizer tracks)', ha='center', color=MUTED, fontsize=9)
        ax.text(9, 0.9105, 'v4  (final)', ha='center', color=MUTED, fontsize=9)
        ax.plot(x[:k + 1], y[:k + 1], color=BLUE, lw=2, marker='o', ms=7, mec='white', mew=1.5, zorder=3)
        for i in range(k + 1):
            ax.annotate('%.4f' % y[i], (x[i], y[i]), xytext=(0, 9), textcoords='offset points',
                        ha='center', fontsize=8.5, color=INK if i == k else MUTED)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0.862, 0.915)
        ax.set_xticks(x)
        ax.set_xticklabels([l for l, _, _ in JOURNEY], fontsize=8)
        ax.set_ylabel('validation accuracy (3-seed mean)')
        ax.grid(axis='y', color=GRID)
        ax.set_axisbelow(True)
        fig.texts[:] = []
        fig.text(0.08, 0.93, 'One change at a time: %.4f -> %.4f' % (y[0], y[k]),
                 fontsize=12, color=INK, fontweight='bold')
        fig.text(0.08, 0.875, 'step %d/%d: %s' % (k + 1, n, JOURNEY[k][2]), fontsize=9.5, color=MUTED)

    anim = FuncAnimation(fig, draw, frames=n * step + hold, interval=1)
    anim.save(os.path.join(OUT, 'accuracy_journey.gif'), writer=PillowWriter(fps=6))
    plt.close(fig)


# ---------------------------------------------------------------- 2. 400 epochs: train vs val
def train_vs_val():
    V, T = [], []
    for s in (0, 1, 2):
        with open(os.path.join(ROOT, 'v4', 'results', 'kangwoo', 'kangwoo_long_exp08_seed%d_progress.csv' % s),
                  encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        V.append([float(r['val_acc']) for r in rows])
        T.append([float(r['train_acc']) for r in rows])
    v, t = np.mean(V, axis=0), np.mean(T, axis=0)       # epochs 0..400
    ep = np.arange(len(v))
    assert len(v) == 401
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=90)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.12)
    ks = list(range(1, 401, 4)) + [400] * 20             # epochs drawn per frame (+ hold at the end)

    def draw(i):
        k = ks[i]
        ax.clear()
        ax.fill_between(ep[1:k + 1], v[1:k + 1], t[1:k + 1], color=ORANGE, alpha=0.12, lw=0)
        ax.plot(ep[1:k + 1], t[1:k + 1], color=ORANGE, lw=1.6, label='train')
        ax.plot(ep[1:k + 1], v[1:k + 1], color=BLUE, lw=1.6, label='validation')
        if k >= 53:
            ax.axvline(53, color=MUTED, ls='--', lw=1)
            ax.text(56, 0.858, 'submitted model: 53 epochs', color=MUTED, fontsize=8.5)
        ax.set_xlim(0, 400)
        ax.set_ylim(0.85, 1.0)
        ax.set_xlabel('epoch  (1 epoch = 48,000 images = 375 weight updates)')
        ax.set_ylabel('accuracy (3-seed mean)')
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
        ax.legend(loc='center right', frameon=False)
        fig.texts[:] = []
        fig.text(0.08, 0.93, 'Training longer = memorizing: train -> %.3f, validation stays ~%.3f'
                 % (t[k], v[max(1, k - 9):k + 1].mean()), fontsize=12, color=INK, fontweight='bold')
        fig.text(0.08, 0.875, 'epoch %3d   train %.4f   val %.4f   gap %.1f%%p'
                 % (k, t[k], v[k], (t[k] - v[k]) * 100), fontsize=9.5, color=MUTED, family='monospace')

    anim = FuncAnimation(fig, draw, frames=len(ks), interval=1)
    anim.save(os.path.join(OUT, 'train_vs_val_400.gif'), writer=PillowWriter(fps=12))
    plt.close(fig)


# ---------------------------------------------------------------- 3. English copies of the v3/v4 report figures
# Same data and layout as v3/experiments/report_figures.py (fig 1) and v4/experiments/report_figures_v4.py
# (figs 2-4); only the labels are English. The Korean originals stay in v3/ and v4/ for their reports.
OUT_EN = os.path.join(OUT, 'en')
V3R, V4R = os.path.join(ROOT, 'v3', 'results'), os.path.join(ROOT, 'v4', 'results')
GRAY = '#9a9893'
CLASSES_EN = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def read(*parts):
    with open(os.path.join(*parts), encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def curve(text):
    return np.array([float(v) for v in text.split()])     # curves are stored space-separated


def style(ax, grid_axis='y'):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_en(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_EN, name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def optimizers_en():
    """v3 fig 1: baseline vs tuned val for the 4 optimizers ([100]x4, 3 seeds x 20 epochs)"""
    opts = [('sgd', 'SGD'), ('momentum', 'Momentum'), ('adagrad', 'AdaGrad'), ('adam', 'Adam')]
    tuned = {'sgd': 'sgd_confirm.csv', 'momentum': 'momentum_confirm_lr0.01.csv',
             'adagrad': 'adagrad_confirm.csv', 'adam': 'adam_confirm.csv'}    # same files as v3 s2_compare.py

    def stats(o, f):
        v = np.array([float(r['val_acc']) for r in read(V3R, o, f)])
        return v.mean(), v.std(ddof=1)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, (o, name) in enumerate(opts):
        for dx, (m, s), mk, col, lab, ha in ((-0.13, stats(o, '%s_baseline.csv' % o), 'o', BLUE, 'baseline (textbook default lr)', 'right'),
                                             (0.13, stats(o, tuned[o]), 's', ORANGE, 'tuned (manual -> random x2 -> 3-seed confirm)', 'left')):
            ax.errorbar(i + dx, m, yerr=s, fmt=mk, ms=8, color=col, elinewidth=2, capsize=4, label=lab if i == 0 else None)
            ax.annotate('%.4f' % m, (i + dx, m), xytext=(-9 if ha == 'right' else 9, 0), textcoords='offset points',
                        ha=ha, va='center', color=INK if ha == 'left' else MUTED, fontsize=9)
    ax.set_xticks(range(len(opts)))
    ax.set_xticklabels([n for _, n in opts])
    ax.set_xlim(-0.6, len(opts) - 0.4)
    ax.set_ylim(0.860, 0.900)
    ax.set_ylabel('val accuracy (3-seed mean ± std)')
    ax.set_title('Four optimizers, same conditions  ([100]x4 · batch 128 · 20 epochs · same split)', loc='left', color=INK)
    ax.legend(loc='lower right', frameon=False)
    style(ax)
    save_en(fig, 'optimizers.png')


def curves_en():
    """v4 fig 2: learning curves, v3 B6 vs v4 exp08 (3-seed means)"""
    b6 = [read(V3R, 'adam', 'adam_wide_reg_do0.3_ep30_seed%d.csv' % k)[0] for k in (0, 1, 2)]
    e8 = [r for r in read(V4R, 'minseoHan', 'minseoHan_08_stage2_confirm.csv') if r['stage'] == 'exp08_stage2_cand2']
    assert len(e8) == 3
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for rs, lab, ls_, end in ((b6, 'v3 B6', ':', 27), (e8, 'v4 exp08', '-', 53)):
        v = np.mean([curve(r['val_curve']) for r in rs], axis=0)
        t = np.mean([curve(r['train_curve']) for r in rs], axis=0)
        ep = np.arange(len(v))
        ax.plot(ep[1:], v[1:], color=BLUE, linewidth=2, linestyle=ls_, label='%s · val' % lab)
        ax.plot(ep[1:], t[1:], color=ORANGE, linewidth=2, linestyle=ls_, label='%s · train' % lab)
        ax.axvline(end, color=GRAY, linewidth=1, linestyle='--')
        ax.annotate('%s final: %d epochs\nval %.4f · train %.4f' % (lab, end, v[end], t[end]),
                    (end, 0.858), xytext=(-4, 0), textcoords='offset points', ha='right', color=MUTED, fontsize=8)
    ax.set_xlim(1, 56)
    ax.set_ylim(0.85, 0.985)
    ax.set_xlabel('epoch')
    ax.set_ylabel('accuracy (3-seed mean)')
    ax.set_title('Lower learning rate, longer training  (v3 B6, 30 epochs vs v4 exp08, 55 epochs)', loc='left', color=INK)
    ax.legend(loc='upper left', frameon=False, fontsize=8.5, ncol=2)
    style(ax)
    save_en(fig, 'curves_b6_vs_exp08.png')


def confusion(*parts):
    """confusion csv (rows = true class, Korean column names in the fixed class order) -> 10x10 array"""
    rows = read(*parts)
    names = [c for c in rows[0] if c != 'true']
    return np.array([[int(r[c]) for c in names] for r in rows])


def errors_en():
    """v4 fig 3: per-class accuracy (vs v3 B6) + confusion matrix, test t10k (evaluated once, after the model was final)"""
    conf = confusion(V4R, 'report', 'report_v4_confusion_test.csv')
    conf3 = confusion(V3R, 'final', 'final_confusion_test.csv')
    acc4, acc3 = conf.diagonal() / conf.sum(axis=1), conf3.diagonal() / conf3.sum(axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={'width_ratios': [1, 1.25]})
    order = np.argsort(acc4)
    ax1.barh(range(10), acc4[order], color=BLUE, height=0.6, label='v4 final (exp08)')
    ax1.plot(acc3[order], range(10), '|', color=INK, ms=16, mew=2, label='v3 midterm (B6)')
    for k, i in enumerate(order):
        ax1.text(1.0, k, '  v4 %.1f%%  ·  v3 %.1f%%' % (acc4[i] * 100, acc3[i] * 100), va='center', color=INK, fontsize=8.5)
    ax1.set_yticks(range(10))
    ax1.set_yticklabels([CLASSES_EN[i] for i in order])
    ax1.set_xlim(0.5, 1.2)
    ax1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel('per-class accuracy (1,000 images each)')
    ax1.set_title('Final model, per-class accuracy  (overall %.2f%%)' % (np.trace(conf) / conf.sum() * 100), loc='left', color=INK)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.45, -0.12), ncol=2, frameon=False, fontsize=8.5)
    style(ax1, 'x')
    off = conf.astype(float)
    np.fill_diagonal(off, np.nan)                       # colour only the mistakes
    im = ax2.imshow(off, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f5f9fe', BLUE, '#0d366b']))
    for i in range(10):
        for j in range(10):
            if i != j and conf[i, j] >= 15:
                ax2.text(j, i, conf[i, j], ha='center', va='center', fontsize=7.5,
                         color='white' if conf[i, j] > np.nanmax(off) * 0.5 else INK)
    ax2.set_xticks(range(10))
    ax2.set_xticklabels(CLASSES_EN, rotation=45, ha='right', fontsize=8)
    ax2.set_yticks(range(10))
    ax2.set_yticklabels(CLASSES_EN, fontsize=8)
    ax2.set_xlabel('predicted')
    ax2.set_ylabel('true')
    ax2.set_title('What gets confused with what  (diagonal removed, counts >= 15 shown)', loc='left', color=INK, fontsize=10)
    fig.colorbar(im, ax=ax2, fraction=0.04, label='wrong predictions')
    save_en(fig, 'errors.png')
    return conf


def error_examples_en(conf):
    """v4 fig 4: the 4 most confused pairs, first 8 test images of each in t10k order (not cherry-picked)"""
    sys.path.insert(0, os.path.join(ROOT, 'v4'))
    from data import mnist_reader
    x_test, _ = mnist_reader.load_mnist(os.path.join(ROOT, 'v4', 'data', 'fashion'), kind='t10k')   # display only
    wrong = read(V4R, 'report', 'report_v4_wrong_test.csv')
    pairs = sorted(((conf[i, j], i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:4]
    fig, axes = plt.subplots(len(pairs), 8, figsize=(10, 5.6))
    for row, (n, i, j) in enumerate(pairs):
        idx = [int(r['index']) for r in wrong if int(r['true']) == i and int(r['pred']) == j][:8]
        for col, ax in enumerate(axes[row]):
            ax.imshow(x_test[idx[col]].reshape(28, 28), cmap='gray_r')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():       # full light frame (the global style hides top/right spines)
                s.set_visible(True)
                s.set_color(GRID)
        axes[row, 0].set_ylabel('%s -> %s\n%d images' % (CLASSES_EN[i], CLASSES_EN[j], n), rotation=0, ha='right',
                                va='center', color=INK, fontsize=9.5, labelpad=10)
    fig.suptitle('The 4 most confused pairs (true -> predicted): first 8 in test order, not cherry-picked',
                 x=0.02, ha='left', color=INK, fontsize=10)
    save_en(fig, 'error_examples.png')


if __name__ == '__main__':
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'     # gif | png | all
    os.makedirs(OUT_EN, exist_ok=True)
    if what in ('gif', 'all'):
        journey()
        train_vs_val()
    if what in ('png', 'all'):
        optimizers_en()
        curves_en()
        error_examples_en(errors_en())
    for d in (OUT, OUT_EN):
        for f in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, f)):
                print('%-32s %6.0f KB' % (os.path.relpath(os.path.join(d, f), OUT), os.path.getsize(os.path.join(d, f)) / 1024))
