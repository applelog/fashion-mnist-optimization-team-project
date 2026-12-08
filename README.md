<div align="center">

# Fashion-MNIST with a from-scratch NumPy MLP
### What actually moves validation accuracy when you can only use textbook chapters 4–6

**English** · [한국어](README.ko.md)

![python](https://img.shields.io/badge/python-3.8-3776AB?logo=python&logoColor=white)
![numpy only](https://img.shields.io/badge/framework-NumPy%20only-013243?logo=numpy&logoColor=white)
![no GPU](https://img.shields.io/badge/GPU-none-lightgrey)
![val](https://img.shields.io/badge/val-0.9064%20%C2%B1%200.0019-2a78d6)
![test](https://img.shields.io/badge/test%20(t10k)-0.8983-555555)
![competition](https://img.shields.io/badge/competition-tied%201st%20of%2013-eb6834)

Team 13 · 2026 Neural Networks course · 김강우 · 유민 · 한민서

</div>

> [!NOTE]
> This repository is a **finished study**, kept as a reference for anyone tuning a small MLP under tight rules.
> Every number below comes from a csv in this repo. Bad results were never deleted, and the test set was never used to make a decision.

```text
dataset    Fashion-MNIST, 28×28 grayscale, 10 classes       train 60,000 → 48,000 train / 12,000 val (split seed 0)
model      MultiLayerNetExtend (Affine–ReLU ×3 → Affine–Softmax), [1024, 512, 128], He init, dropout 0.3014, no BatchNorm
optimizer  Adam lr 1.927e-4 (β1 0.9, β2 0.999), weight decay 9.594e-6, batch 128, 53 epochs
result     val 0.9064 ± 0.0019 (3 seeds) · test 0.8983 (t10k, measured once) · competition 0.91 / 0.82 (tied 1st of 13)
stack      Python 3.8 · NumPy · matplotlib — the textbook's own layers/optimizers, no deep-learning framework, CPU only
```

## TL;DR — ten findings

| # | Finding | Evidence |
|---|---|---|
| F1 | **The optimizer matters less than its learning rate.** After tuning, SGD / Momentum / AdaGrad / Adam ended within 0.55%p. SGD alone gained +1.70%p just from its learning rate. | [§4.1](#41-optimizer-choice--learning-rate) |
| F2 | **Width and dropout beat depth.** Adam 0.8904 → 0.9006 came from a 1024-wide first layer, and dropout 0.3 cut the train−val gap from 7.3%p to 4.7%p. | [§4.2](#42-width--dropout-beat-depth) |
| F3 | **BatchNorm "just switched on" hurts.** At the same learning rate the gap grew to 8.5%p. Re-searching lr and dropout with BN still plateaued at ≈0.90. | [§4.3](#43-batchnorm-did-not-pay-off-here) |
| F4 | **Single-seed winners disappear.** A search winner at 0.9025 was 0.8957 over 3 seeds, and a BN search winner did the same. | [§4.4](#44-single-seed-winners-disappear) |
| F5 | **Short-budget search is biased toward large learning rates.** 5-epoch winners fell below baseline when trained for 20 epochs. | [§4.4](#44-single-seed-winners-disappear) |
| F6 | **The last +0.58%p came from patience, not new tricks.** Same techniques, half the learning rate, twice the epochs. | [§4.5](#45-lower-lr--longer-training) |
| F7 | **Past ~53 epochs you only memorize.** In a 400-epoch run train reaches 0.999 while val stays ≈0.906. | [§4.6](#46-training-for-400-epochs) |
| F8 | **10-image test sets are mostly noise.** The same model scores 7–10/10 depending on the epoch. A 0.7 had a 4% chance for a model that averages 9.15/10. | [§4.7](#47-small-test-sets-are-noise) |
| F9 | **The MLP's ceiling is shirts.** Shirt accuracy is 66.5%, and the four "tops" classes cause most errors, so a CNN is the next step. | [§4.8](#48-what-the-final-model-gets-wrong) |
| F10 | **Selecting on validation transferred to unseen data.** Val and test ranks agreed (rank correlation 0.97 over 9 candidates). Unseen competition sets: 0.91 and 0.82 (the top score on the harder set). | [§5](#5-final-model--competition) |

<p align="center"><img src="docs/assets/accuracy_journey.gif" width="760" alt="validation accuracy from the assignment baseline (0.8679) to the final model (0.9064), one change at a time"></p>

---

## Contents
1. [Problem & constraints](#1-problem--constraints)
2. [Protocol (the part worth copying)](#2-protocol-the-part-worth-copying)
3. [Timeline v1 → v4](#3-timeline-v1--v4)
4. [Findings](#4-findings)
5. [Final model & competition](#5-final-model--competition)
6. [Related work](#6-related-work)
7. [Lessons, limitations, next steps](#7-lessons-limitations-next-steps)
8. [Slides](#8-slides)
9. [Reproduce](#9-reproduce)
10. [Repository layout](#10-repository-layout)
11. [References](#11-references) · [Team](#team) · [License](#license)

---

## 1. Problem & constraints

| Rule (from the course brief) | How it shaped the work |
|---|---|
| Use only *Deep Learning from Scratch* ch. 4–6 | NumPy `MultiLayerNetExtend` + `Trainer` from the textbook. Techniques: SGD / Momentum / AdaGrad / Adam, Xavier / He, BatchNorm, weight decay, dropout, validation-based search. No CNN (ch. 7). |
| ≤ 6 layers | At most 5 hidden layers + output. The code asserts this before training. |
| Manual search, then **randomized search** | Every track ran manual → random (2 rounds) → confirmation. |
| Train/val only; **test only for evaluation** | 48,000 / 12,000 split. t10k is touched only after a candidate is final. |
| Submit one pickled `MultiLayerNet(Extend)`; the grader feeds raw 0–255 pixels from `Neural_net/Competition` | We train on 0–1 inputs, so we fold the scaling into the weights before pickling (see [§2](#2-protocol-the-part-worth-copying)). |

The grader is the professor's script: unpickle `network_Team13.pkl`, then call `network.accuracy(x_test, t_test)` on a fresh sample drawn from Fashion-MNIST t10k.

## 2. Protocol (the part worth copying)

```mermaid
flowchart LR
    A["baseline<br/>assignment-4 setup<br/>[100]×4, 20 ep, 3 seeds"] --> B["manual search<br/>lr × 5, 10 ep"]
    B --> C["random search<br/>lr=10^U(a,b), wd=10^U(c,d)<br/>30 trials × 5 ep"]
    C --> D["round 2<br/>narrow to top-5 range<br/>30 more trials"]
    D --> E["confirm<br/>top-2 × 3 seeds × 20 ep"]
    E --> F["one change at a time<br/>structure · init · BN · dropout"]
    F --> G["finalize<br/>train 48k, seed 0"]
    G --> H(["test t10k once<br/>+ pickle"])
    style H fill:#fde8e0,stroke:#eb6834
    style E fill:#e3eefb,stroke:#2a78d6
```

| Knob | Fixed value | Why |
|---|---|---|
| data split | train 48,000 / val 12,000, `SPLIT_SEED = 0`, inputs scaled to 0–1 | Same as the textbook. Everyone compares on the same 12,000 images. |
| seeds | 0, 1, 2 for every confirmation; report mean ± std | One run is luck (F4). |
| budget | random search 30 trials × 5 epochs, at most 2 rounds per track | Equal budget per optimizer, so the comparison is fair. |
| shared config | [`team_common.py`](v4/experiments/team_common.py), edited by the lead only | Nobody's numbers drift. |

**Decision rule.** Rank candidates by mean validation accuracy. A candidate counts as *similar* to the best one when

```text
best_mean − mean  <  max(0.5 %p, std_best + std_candidate)
```

Otherwise it counts as *lower*. Among similar candidates we keep the one with the smaller seed spread or the smaller train−val gap. Why 0.5%p: on 12,000 images at ≈90% accuracy the sampling error alone is √(0.9·0.1/12000) ≈ ±0.27%p.

**Shipping a model the grader can read.** The network was trained on x/255, but the grader feeds raw pixels. Because (x/255)·W1 = x·(W1/255), we divide the first weight matrix by 255, then assert that the predictions match before and after. Each layer caches its last input, so we run a 1-sample `predict` before pickling (protocol 4). Our pickle is 22.6 MB; the grader's example pickle was 49 MB. We load every received pickle with a whitelist unpickler (`common.*`, `numpy.*`, `OrderedDict` only).

## 3. Timeline v1 → v4

```mermaid
flowchart LR
    v1["<b>v1</b> · 11/25<br/>quick A/B scripts<br/>layers, optimizers<br/>(1,000-image eval)"] --> v2["<b>v2</b> · 11/25<br/>brief-driven design<br/>staged plan + lib<br/>(framework, not run)"]
    v2 --> v3["<b>v3</b> · 11/28–12/01<br/>4 optimizer tracks<br/>shared protocol<br/>→ B6: val 0.9006"]
    v3 --> v4["<b>v4</b> · 12/02–12/08<br/>re-tune B6 · BN · 400 ep<br/>→ exp08: val 0.9064"]
    v4 --> c(["competition 12/08<br/>tied 1st of 13"])
    style v4 fill:#e3eefb,stroke:#2a78d6
    style c fill:#fde8e0,stroke:#eb6834
```

| Version | Period | What it was | Outcome | Docs |
|---|---|---|---|---|
| **v1** | 11/25 | Single-file scripts (`baseline.py`, `compare.py`): SGD baseline and an A/B over layers and optimizers. Accuracy measured on 1,000 samples, seed 42. | Showed we needed one shared protocol, not ad-hoc comparisons. | [`v1/`](v1) |
| **v2** | 11/25 | Re-designed from the course brief: stages 0 → 1a–1c (depth, width, activation) → 2a–2d (optimizer, init, BN, regularization) → 3 manual → 4 random search → final → check. Introduced the "one change at a time, 3 seeds, ±0.5%p" rules. | Superseded by v3 before full runs. The rules carried over. | [`v2/README.md`](v2/README.md) |
| **v3** | 11/28–12/01 | One track per member. **SGD · Adam (김강우), Momentum (유민), AdaGrad (한민서)** all on the same `[100]×4` baseline, followed by structure, init, BN and dropout studies. | **B6** = Adam [1024, 512, 256] + dropout 0.3: val 0.9006 ± 0.0008, test 0.8935. Midterm presentation. | [`v3/README.md`](v3/README.md) (KR) |
| **v4** | 12/02–12/08 | Re-tuned B6 (exp06 → 07 → 08, 한민서). BN re-search (김강우). Other teams' recipes (유민). 400-epoch and 60k-image checks. | **exp08**: val 0.9064 ± 0.0019, test 0.8983. Final presentation and competition. | [`v4/README.md`](v4/README.md) (KR) |

## 4. Findings

> Figures inside `v3/` and `v4/` have Korean labels. The GIFs in this README are generated by [`docs/make_readme_figures.py`](docs/make_readme_figures.py).

### 4.1 Optimizer choice < learning rate

Same net (`[100]×4`, He, ReLU, batch 128, 20 epochs), each optimizer tuned by the same search budget:

| Optimizer (owner) | Baseline val | Tuned lr | Tuned wd | Tuned val (3 seeds) | Δ |
|---|---|---|---|---|---|
| SGD (김강우) | 0.8679 | 0.01 → **0.115** | 3.49e-7 | 0.8849 ± 0.0043 | **+1.70%p** |
| Momentum (유민) | 0.8854 | 0.01 (kept) | 0 | 0.8854 ± 0.0030 | +0.00%p |
| AdaGrad (한민서) | 0.8867 | 0.0101 | 1.03e-6 | 0.8881 ± 0.0028 | +0.14%p |
| **Adam** (김강우) | 0.8885 | 7.83e-4 | 1.02e-6 | **0.8904 ± 0.0035** | +0.19%p |

- The spread between best and worst is **0.55%p**, so all four count as *similar* under the rule.
- The textbook default lr = 0.01 was simply too small for SGD.
- Adam was picked for three reasons: highest mean, least sensitive to lr (0.0005–0.0022 all landed at 0.878–0.882), and still best after widening.
- Untuned baselines ranked the same on test (SGD 0.8600 < Momentum 0.8770 < AdaGrad 0.8778 < Adam 0.8856), measured after selection.

![optimizer comparison](v3/results/report/report_1_optimizers.png)

### 4.2 Width + dropout beat depth

| Step (Adam, 3 seeds) | Change | val |
|---|---|---|
| tuned | `[100]×4`, lr 7.83e-4 | 0.8904 ± 0.0035 |
| wider | `[512, 256, 128, 64]` | 0.8924 ± 0.0044 |
| search round 3 | lr 3.91e-4, wd 3.21e-5 | 0.8970 ± 0.0020 |
| one layer less | `[512, 256, 128]` | 0.8983 ± 0.0031 |
| **wide first layer** | **`[1024, 512, 256]`** | **0.9006 ± 0.0018** (first 3-seed mean ≥ 0.90) |
| + dropout 0.3 (B6) | 27 epochs | **0.9006 ± 0.0008**, gap 7.3 → 4.7%p |

<details><summary>Rejected attempts (kept on purpose)</summary>

| Attempt | val (3 seeds) | Why it lost |
|---|---|---|
| 30 epochs, no dropout | 0.8949 ± 0.0053 | overfits (train 0.963) |
| `[512, 512, 256, 128]` | 0.8959 ± 0.0055 | deeper ≠ better |
| `[512, 256]` (2 hidden) | 0.8963 ± 0.0003 | too shallow |
| search round 4 | 0.8957 ± 0.0035 | its 0.9025 winner was one lucky seed (F4) |
| Xavier init | 0.8967 ± 0.0002 | He 0.8983 (ReLU → He, as expected) |
| SGD 40 epochs, lr 0.177 | 0.6296 ± 0.4598 | seed 0 diverged after epoch 24 |
| depth sweep (100 units each, 10 ep) | 6 layers 0.8818 < 5 layers 0.8844 | width was the consistent lever |

</details>

### 4.3 BatchNorm did not pay off here

`[1024, 512, 256]`, Adam, seed 0, 20 epochs (v3). One change at a time:

| Condition | val | train | gap |
|---|---|---|---|
| He (reference) | 0.9026 | 0.9635 | 6.1%p |
| + BatchNorm | 0.8917 | **0.9765** | **8.5%p** |
| + dropout 0.3 | 0.8988 | 0.9364 | 3.8%p |
| BN + dropout 0.3 | 0.8939 | 0.9477 | 5.4%p |

In v4 we gave BN a fair shot with its own random search (lr = 10^U(−3.7, −2.5), dropout = U(0.1, 0.5), 18 × 20 epochs). We then confirmed the top 2 with 3 seeds × 53 epochs:

| `[1024, 512, 128]`, wd 9.594e-6 | lr | dropout | val (3 seeds) | gap |
|---|---|---|---|---|
| **exp08, BN off (final)** | 1.93e-4 | 0.30 | **0.9064 ± 0.0019** | 6.6%p |
| exp08 + BN | 1.93e-4 | 0.30 | 0.8999 ± 0.0014 | 8.2%p |
| BN + search #1 | 4.09e-4 | 0.25 | 0.8991 ± 0.0031 | 8.6%p |
| BN + search #2 | 8.80e-4 | 0.11 | 0.8984 ± 0.0023 | 8.7%p |

- With dropout and weight decay already in place, BN only fit train better.
- The expected benefit of large learning rates didn't show up: lr ≥ 1.3e-3 mostly ranked at the bottom.

### 4.4 Single-seed winners disappear

| What looked like a win | After 3 seeds |
|---|---|
| v3 Adam search round 4: **0.9025** (seed 0) | 0.8957 ± 0.0035 |
| v4 BN search #1: 0.8992 vs exp08+BN 0.8911 (seed 0, 20 ep) | 0.8991 ± 0.0031 vs 0.8999 ± 0.0014, i.e. *similar* |
| 5-epoch search winners (Adam, Momentum) | below baseline at 20 epochs (short budgets favor large lr, as Hyperband warns) |

That is why every candidate went through a *confirm* stage of 3 seeds at full length.

### 4.5 Lower LR × longer training

v4 kept every technique from v3 and only re-tuned parameters (한민서, exp06 → 08):

| Stage | Key change | val (3 seeds) | test (record only) |
|---|---|---|---|
| v3 B6 | `[1024, 512, 256]`, lr 3.91e-4, 27 ep | 0.9006 ± 0.0008 | 0.8935 |
| exp06 | `[1024, 512, 128]`, lr 3.95e-4, 32 ep | 0.9014 ± 0.0008 | 0.8924 |
| exp07 | lr 2.50e-4, 42 ep | 0.9042 ± 0.0018 | 0.8966 |
| **exp08** | **lr 1.93e-4, 53 ep** | **0.9064 ± 0.0019** | **0.8983** |

- Both curves overlap up to about epoch 30.
- With half the learning rate, val keeps creeping up after that and peaks at epoch 53. The cost: the gap grows from 4.7 to 6.6%p.

![v3 B6 vs v4 exp08 curves](v4/results/report/report_v4_2_curves.png)

### 4.6 Training for 400 epochs

What does "more epochs" buy? We trained exp08's settings to 400 epochs (3 seeds, about 5 h on CPU). One epoch is 375 weight updates.

<p align="center"><img src="docs/assets/train_vs_val_400.gif" width="760" alt="train accuracy rises to 0.999 over 400 epochs while validation stays near 0.906"></p>

| epoch | train | val (3 seeds) | gap |
|---|---|---|---|
| 10 | 0.9060 | 0.8866 | 1.9%p |
| **53 (submitted)** | 0.9720 | 0.9064 | 6.6%p |
| 100 | 0.9890 | 0.9068 | 8.2%p |
| 400 | 0.9990 | 0.9070 | 9.2%p |

- The best 10-epoch window (337–346) averages 0.9078, which is +0.4%p over the window around epoch 53. That is *similar* under our rule, at 6–7× the compute.
- We also tried training on all 60,000 images (train + val) at 53 epochs: test 0.9006 vs 0.8983, inside the ±0.3%p sampling error. It leaves no validation set to detect overfitting, so it was not adopted.

### 4.7 Small test sets are noise

The professor's example file had only **10 images**.

- The midterm model B6 scored 0.7 on it. That was not a bug: it missed two T-shirts and a coat, its weakest classes.
- Using B6's per-class test accuracy, the expected score is 9.15/10, and P(≤ 7) ≈ 4%.
- To see how noisy a 10-image score is, we re-trained the 400-epoch runs and scored **all 1,200 checkpoints**. The seed 0 · epoch 53 checkpoint matches the submitted pickle (max weight diff 5e-14).

| checkpoints | 10/10 | 9/10 | 8/10 | 7/10 | 6/10 |
|---|---|---|---|---|---|
| 1,200 (3 seeds × 400 epochs) | 8% | 54% | 31% | 6% | 1% |

- After epoch 53 the mean stays flat at 8.6–8.8/10. Neighbouring epochs flip between 7 and 10.
- Image #8 (a T-shirt read as a shirt) is wrong in 85% of the checkpoints.
- **Never pick an epoch on a 10-image score.**

![professor's 10 images per epoch](v4/results/kangwoo/kangwoo_long_exp08_prof10.png)

### 4.8 What the final model gets wrong

On t10k (evaluated once, after the model was final):

- **Strong (> 96%):** trousers, bag, sneaker, sandal, ankle boot.
- **Weak:** dress 88.3, coat 86.4, T-shirt 86.1, pullover 84.9 and **shirt 66.5%** (335 of the 1,017 errors).
- **Top confusions:** shirt → T-shirt 117, T-shirt → shirt 100, shirt → pullover 98, shirt → coat 96.
- An MLP flattens 28×28 pixels into a vector, so collars, buttons and sleeves are only a few pixels apart. Spatial features (a CNN, ch. 7) are the obvious next step; they were out of scope.

![per-class accuracy and confusion matrix](v4/results/report/report_v4_3_errors.png)
![most confused pairs](v4/results/report/report_v4_4_error_examples.png)

## 5. Final model & competition

```python
# v4/experiments/minseoHan/final_save_minseo.py — the submitted network_Team13.pkl (22.57 MB)
final_cfg = {
    "hidden_size_list": [1024, 512, 128],   # 4 Affine layers (≤ 6)
    "activation": "relu",
    "weight_init_std": "he",
    "use_batchnorm": False,
    "use_dropout": True,  "dropout_ratio": 0.3014,
    "weight_decay_lambda": 9.594154960468419e-06,
    "optimizer": "adam",
    "optimizer_param": {"lr": 0.0001927194678927587, "beta1": 0.9, "beta2": 0.999},
    "mini_batch_size": 128,
    "epochs": 53,
    "seed": 0,                               # confirmation used seeds 0, 1, 2
}
```

| | v3 B6 (midterm) | **v4 exp08 (final)** |
|---|---|---|
| validation (12,000, 3 seeds) | 0.9006 ± 0.0008 | **0.9064 ± 0.0019** |
| train − val | 4.7%p | 6.6%p |
| test t10k (10,000, once) | 0.8935 | **0.8983** |
| professor's 10-image example | 0.7 | 0.9 |
| **competition** (unseen samples, 13 teams) | — | **data1 0.91** (median of 13 teams: 0.91) · **data2 0.82** (best, tied) |
| **final grade** | — | presentation 14.5 + competition 5/5 = **19.5, tied 1st of 13** |

Every team scored lower on data2 (range 0.65–0.82), so it was the harder set, and our validation-selected model held up best on it.

## 6. Related work

| Paper | Claim | Our result | Verdict |
|---|---|---|---|
| Xiao et al. 2017 (Fashion-MNIST) | sklearn MLPClassifier best test 0.871, table best SVC 0.897 | NumPy MLP test 0.8983 | **+2.7%p over their MLP**, above their best SVC |
| Choi et al. 2019 | optimizer rankings depend on tuning protocol | 4 optimizers within 0.55%p after tuning | agrees |
| Wilson et al. 2017 | adaptive methods learn fast and may generalize worse | Adam rose fastest and stalled at epoch 12, but was never worse than SGD | partly |
| Ioffe & Szegedy 2015 (BN) | allows higher lr, regularizes | no gain with dropout + wd in place, larger gap | partly / no |
| Li et al. 2019 (Dropout × BN) | variance shift when combined | BN + dropout < dropout alone | agrees |
| Srivastava et al. 2014 (Dropout) | reduces overfitting | gap 7.3 → 4.7%p | agrees |
| He et al. 2015 / Glorot & Bengio 2010 | He init for ReLU | He 0.8983 > Xavier 0.8967 | agrees (small) |
| Bergstra & Bengio 2012 | random search, few hyperparameters matter | lr dominates, wd barely matters in range | agrees |
| Li et al. 2018 (Hyperband) | low-budget ranks ≠ full-budget ranks | 5-epoch winners lost at 20 epochs | agrees |
| Keskar et al. 2017 | large batches generalize worse | batch 256 worst at 10 epochs; 32 = 128 at 20 epochs | partly |

## 7. Lessons, limitations, next steps

**Lessons**
1. **Fix the comparison before comparing.** Use the same split, structure, budget and seeds, kept in one shared module.
2. **Treat a single run as an anecdote.** Confirm with ≥ 3 seeds at full length.
3. **Hyperparameters beat technique shopping.** The optimizer spread was 0.55%p. Learning rate (+1.70%p), width with dropout (+1.0%p) and patience (+0.58%p) mattered more.
4. **Keep failed runs.** A worse 6-layer net, BN regressions and a diverged SGD run became the reasons behind each decision.
5. **Small evaluations are noisy.** 10 images ≈ ±10%p per image; even 200 images ≈ ±2.1%p.

**Limitations / next steps**
- Shirt accuracy (66.5%) needs spatial features: a CNN (out of scope here).
- The 6.6%p gap could shrink by re-searching dropout and weight decay for 53 epochs.
- Use 5+ seeds and cross-check with a different split seed. The best-epoch comparison of B6 vs exp08 (+0.48%p) is close to the 0.5%p line.
- Log numbers for every attempt (the other-team recipes in v4 were not logged numerically).

## 8. Slides

| Deck | Date | Content |
|---|---|---|
| [Midterm (v3) — PDF, 13 slides, KR](docs/slides/v3_midterm_2026-12-01.pdf) | 2026-12-01 | protocol, optimizer comparison, structure/BN/dropout, B6, literature |
| [Final (v4) — PDF, 13 slides, KR](docs/slides/v4_final_2026-12-08.pdf) | 2026-12-08 | why B6 scored 0.7, exp06→08, BN re-search, other teams' recipes, error analysis |

## 9. Reproduce

Requires Python 3.8 with NumPy and matplotlib (Pillow for the GIFs). No GPU and no downloads are needed: Fashion-MNIST ships in `v*/data/fashion/`.

```bash
cd v4/experiments/minseoHan
python final_save_minseo.py               # final model: train 48k → test once → ../../Competition/network_Team13_minseo.pkl
```

```bash
cd v4/experiments/kangwoo
python long_epochs_exp08.py 0 quick       # code check (1,000 images, 2 epochs); drop "quick" for the real 400-epoch run
```

```bash
cd v3/experiments
python s2_compare.py                      # v3 four-optimizer comparison table from the stored csv files
```

```bash
python docs/make_readme_figures.py        # regenerate the README GIFs from csv files
```

```bash
cd v4/Competition
python check_Team13.py                    # grade a pickle the way the professor does (needs test_data.pkl, not in git)
```

Seeds are fixed per run. A rerun reproduces the same model: the seed 0 · epoch 53 checkpoint matched the submitted pickle to 5e-14. Thread counts did not change the results.

## 10. Repository layout

```text
.
├── README.md · README.ko.md    this overview (EN · KR)
├── docs/
│   ├── slides/                 midterm & final decks (PDF)
│   ├── assets/                 README GIFs
│   └── make_readme_figures.py
├── v4/                         final (12/02–12/08) — mirrors the grader's Neural_net/ folder
│   ├── README.md               full v4 report (KR)
│   ├── 개발일지.md              experiment log: every run, every number (KR)
│   ├── common/ · data/         textbook code (unmodified) · Fashion-MNIST
│   ├── experiments/            team_common.py · minseoHan/ (exp06–08, final_save) · kangwoo/ (BN, 400 epochs)
│   ├── results/                csv + png per track
│   └── Competition/            check_Team13.py (grader replica)
├── v3/                         midterm (11/28–12/01) — same layout, 4 optimizer tracks, full report
├── v2/ · v1/                   early designs (11/25)
├── 협업가이드.md                 Git workflow guide for the team (KR)
└── LICENSE
```

Not in git on purpose: `*.pkl` (models, the professor's sample data) and the professor's grading script, which contains contact info.

## 11. References

- Xiao, Rasul, Vollgraf (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747) · [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
- Choi et al. (2019). *On Empirical Comparisons of Optimizers for Deep Learning.* [arXiv:1910.05446](https://arxiv.org/abs/1910.05446)
- Wilson et al. (2017). *The Marginal Value of Adaptive Gradient Methods in Machine Learning.* [arXiv:1705.08292](https://arxiv.org/abs/1705.08292)
- Kingma & Ba (2015). *Adam.* [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) · Duchi, Hazan, Singer (2011). *AdaGrad.* JMLR 12
- He et al. (2015). *Delving Deep into Rectifiers.* [arXiv:1502.01852](https://arxiv.org/abs/1502.01852) · Glorot & Bengio (2010). AISTATS
- Ioffe & Szegedy (2015). *Batch Normalization.* [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
- Srivastava et al. (2014). *Dropout.* JMLR 15 · Li et al. (2019). *Disharmony between Dropout and Batch Normalization.* [arXiv:1801.05134](https://arxiv.org/abs/1801.05134)
- Bergstra & Bengio (2012). *Random Search for Hyper-Parameter Optimization.* JMLR 13 · Li et al. (2018). *Hyperband.* [arXiv:1603.06560](https://arxiv.org/abs/1603.06560)
- Keskar et al. (2017). *On Large-Batch Training for Deep Learning.* [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
- Textbook code: [WegraLee/deep-learning-from-scratch](https://github.com/WegraLee/deep-learning-from-scratch) (`common/`, `ch06/`)

## Team

| | Role |
|---|---|
| **김강우** (lead) | shared experiment framework, SGD & Adam tracks, structure/regularization studies, BN re-search, 400-epoch analysis, reports |
| **유민** | Momentum track, BN comparison, review of other teams' methods |
| **한민서** | AdaGrad track, stages 0–5, v4 re-tuning (exp06–08 → final model), pickle size reduction |

## License

© 2026 Team 13 (김강우, 유민, 한민서). All rights reserved. Experiment code, results and documents may not be copied, modified, redistributed, or reused in other coursework or competitions without permission. Textbook code (`common/`, `ch06/`) and Fashion-MNIST data follow their original MIT licenses. See [LICENSE](LICENSE).
