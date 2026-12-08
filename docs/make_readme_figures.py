# coding: utf-8
"""
Animated figures for the top-level README (English labels).
  docs/assets/accuracy_journey.gif   validation accuracy, milestone by milestone (v3 -> v4)
  docs/assets/train_vs_val_400.gif   exp08 settings trained to 400 epochs: train keeps rising, val plateaus
Run from the repo root:  python docs/make_readme_figures.py      (numpy + matplotlib + pillow, ~1 min)
Reads csv files only (no training, no test data).
"""
import csv, os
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


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    journey()
    train_vs_val()
    for f in sorted(os.listdir(OUT)):
        print('%-26s %6.0f KB' % (f, os.path.getsize(os.path.join(OUT, f)) / 1024))
