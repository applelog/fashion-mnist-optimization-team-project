# coding: utf-8
"""
v2 동작 코드 — experiments.py 가 부른다. 팀원은 고치지 않는다 (설정은 experiments.py).

안내문(팀플안내 PDF) 기준으로 지키는 규칙
  - 교재 4·5·6장 코드만 사용: 모델은 common/ 의 MultiLayerNetExtend, 학습은 common/ 의 Trainer
  - 6층 이하: 은닉층 최대 5개 + 출력층 = Affine 6층 (build_network 에서 검사)
  - 학습에는 학습/검증 데이터만 사용: train 60,000장을 train 48,000 / val 12,000 으로 나눠 씀
  - 테스트 데이터는 성능평가 때만: load_test() 는 run_final() 에서만 호출

구성
  1. 데이터·모델·학습      load_train_val, load_test, build_network, train
  2. 비교 실험 실행·기록   run_comparison, sample_space, run_stage  → results/<단계>.csv
  3. 비교 분석             analyze, progress                       → 표(.md)·그래프(.png)
  4. 최종·제출 확인        run_final, run_check                    → network_TeamN.pkl
  5. 명령 처리             main
"""
import sys
import csv
import json
import time
import pickle
import subprocess
from datetime import datetime
from pathlib import Path

# ---- 경로: 저장소 루트(= 수업 '신경망/' 폴더 역할)에 common/, Neural_Net/ 이 있다 ----
V2 = Path(__file__).resolve().parent
REPO = V2.parent
NN = REPO / "Neural_Net"
COMP = NN / "Competition"
RESULTS = V2 / "results"
sys.path[:0] = [str(REPO), str(NN)]  # common(교재 코드), data(mnist_reader) 를 import 하기 위함

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 창 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager

from data import mnist_reader
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer

# 그래프 한글 깨짐 방지: 설치된 한글 폰트만 사용 (윈도우 Malgun Gothic, 맥 AppleGothic, 리눅스 NanumGothic) + 음수 부호 표시
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in _installed] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 모든 실험이 공유하는 고정값 (바꾸면 실험끼리 비교가 안 됨) ----
SPLIT_SEED = 42        # train/val 분할 난수 → 모든 팀원이 같은 val 12,000장으로 평가
VAL_RATIO = 0.2        # 60,000장 중 20% 를 검증용으로
EVAL_SAMPLES = 1000    # 학습 곡선: epoch마다 앞 1,000장으로만 정확도 측정 (속도 때문)
NORMALIZE = True       # 픽셀 0~255 → 0~1. ⚠ 교수님 test_data.pkl 형식과 같아야 함 (check 명령으로 확인)
MAX_HIDDEN_LAYERS = 5  # 안내문 "6층 이하" → 은닉층 5개 + 출력층 1개
NOISE = 0.005          # 판정: 0.5%p 미만 차이는 '비슷함' (Competition 200장에서 1장 = 0.5%p)
LOG_KEYS = {"LR", "WEIGHT_DECAY"}  # 그래프에서 로그 축으로 그릴 값


# =====================================================================
# 1. 데이터 · 모델 · 학습
# =====================================================================
def preprocess(x):
    """입력 전처리. pkl 만 제출하므로 Competition 데이터도 이 형식이어야 정확도가 나온다."""
    x = x.astype(np.float32)
    return x / 255.0 if NORMALIZE else x


def load_train_val():
    """학습 데이터(60,000장)를 읽어 train / val 로 나눈다. test 는 읽지 않는다."""
    x, t = mnist_reader.load_mnist(str(NN / "data" / "fashion"), kind="train")
    x, t = preprocess(x), t.astype(np.int64)
    idx = np.random.default_rng(SPLIT_SEED).permutation(len(x))
    n_val = int(len(x) * VAL_RATIO)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return x[train_idx], t[train_idx], x[val_idx], t[val_idx]


def load_test():
    """테스트 데이터(10,000장). 안내문: 성능평가 때만 사용 → run_final 에서 한 번만 호출."""
    x, t = mnist_reader.load_mnist(str(NN / "data" / "fashion"), kind="t10k")
    return preprocess(x), t.astype(np.int64)


def build_network(cfg):
    """설정(cfg)대로 교재의 MultiLayerNetExtend 를 만든다. 6층 초과면 에러."""
    if len(cfg["HIDDEN"]) > MAX_HIDDEN_LAYERS:
        raise ValueError(f"은닉층 {len(cfg['HIDDEN'])}개 → {len(cfg['HIDDEN']) + 1}층. 안내문 기준 6층 이하만 허용")
    return MultiLayerNetExtend(
        input_size=784,
        hidden_size_list=cfg["HIDDEN"],
        output_size=10,
        activation=cfg["ACTIVATION"],
        weight_init_std=cfg["WEIGHT_INIT"],
        weight_decay_lambda=cfg["WEIGHT_DECAY"],
        use_dropout=cfg["USE_DROPOUT"],
        dropout_ration=cfg["DROPOUT_RATIO"],  # 교재 코드의 철자(ration) 그대로
        use_batchnorm=cfg["USE_BATCHNORM"],
    )


def train(cfg, x_train, t_train, x_val, t_val, epochs, seed):
    """모델 하나를 학습하고 (모델, 결과 dict) 를 돌려준다.
    x_val 이 None 이면(최종 학습에서 60,000장 전부 사용) val 정확도는 None."""
    np.random.seed(seed)  # 가중치 초깃값 + 미니배치 순서를 고정 → 같은 seed 면 같은 결과
    network = build_network(cfg)
    curve_x, curve_t = (x_val, t_val) if x_val is not None else (x_train, t_train)
    trainer = Trainer(
        network, x_train, t_train, curve_x, curve_t,
        epochs=epochs,
        mini_batch_size=cfg["BATCH_SIZE"],
        optimizer=cfg["OPTIMIZER"],
        optimizer_param={"lr": cfg["LR"]},
        evaluate_sample_num_per_epoch=EVAL_SAMPLES,
        verbose=False,
    )
    start = time.time()
    trainer.train()
    sec = time.time() - start

    train_acc = network.accuracy(x_train, t_train)
    val_acc = network.accuracy(x_val, t_val) if x_val is not None else None
    return network, {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "gap": train_acc - val_acc if val_acc is not None else None,  # 오버피팅 정도
        "sec": sec,
        "train_curve": trainer.train_acc_list,  # 0번째 = 학습 시작 직후, 이후 epoch마다
        "val_curve": trainer.test_acc_list,     # Trainer 의 test_* 이름이지만 실제로는 val
    }


# =====================================================================
# 2. 비교 실험 실행 · 기록 (단계마다 results/<단계>.csv 하나)
# =====================================================================
FIELDS = ["time", "stage", "label", "seed", "epochs",
          "train_acc", "val_acc", "gap", "sec", "config", "train_curve", "val_curve"]


def log_run(path, stage, label, seed, epochs, cfg, res):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "stage": stage, "label": label, "seed": seed, "epochs": epochs,
            "train_acc": f"{res['train_acc']:.4f}",
            "val_acc": f"{res['val_acc']:.4f}",
            "gap": f"{res['gap']:.4f}",
            "sec": f"{res['sec']:.1f}",
            "config": json.dumps(cfg),
            "train_curve": " ".join(f"{a:.4f}" for a in res["train_curve"]),
            "val_curve": " ".join(f"{a:.4f}" for a in res["val_curve"]),
        })


def make_label(change):
    """후보 이름: 기준 설정에서 바꾼 값만 표시 (아무것도 안 바꾸면 'BASE')"""
    return "  ".join(f"{k}={v}" for k, v in change.items()) or "BASE"


def run_comparison(stage, base, candidates, seeds, epochs, labels=None):
    """비교 실험: 후보마다 '기준 설정(base) + 바꾼 값' 으로 seed 개수만큼 학습하고 기록한다.
    → 후보끼리 다른 점은 '바꾼 값' 하나뿐이므로 차이의 원인을 그 값으로 설명할 수 있다."""
    for change in candidates:
        unknown = set(change) - set(base)
        if unknown:
            raise KeyError(f"없는 설정 이름: {unknown} (오타 확인) — 쓸 수 있는 이름: {list(base)}")
        build_network({**base, **change})  # 학습 전에 6층 초과 등 설정 오류를 먼저 잡음

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{stage}.csv"
    if path.exists():
        path.unlink()  # 같은 단계를 다시 돌리면 이전 결과는 지우고 새로 기록

    data = load_train_val()
    labels = labels or [make_label(c) for c in candidates]
    total, k = len(candidates) * len(seeds), 0
    print(f"[{stage}] 후보 {len(candidates)}개 × seed {len(seeds)}개 = {total}회 학습, epoch {epochs}")
    for change, label in zip(candidates, labels):
        cfg = {**base, **change}
        for seed in seeds:
            k += 1
            print(f"[{k}/{total}] {label}  seed={seed} 학습 중...", flush=True)
            _, res = train(cfg, *data, epochs, seed)
            log_run(path, stage, label, seed, epochs, cfg, res)
            print(f"        train {res['train_acc']:.4f}  val {res['val_acc']:.4f}  "
                  f"gap {res['gap']:.4f}  {res['sec']:.0f}s", flush=True)
    print(f"기록: {path.relative_to(REPO)}")
    print(f"분석: python v2/experiments.py analyze {stage}")


def sample_space(space, n, sample_seed):
    """Randomized Search 후보 n개 뽑기 (교재 6.5.2~6.5.3).
    ('log', a, b): 10^uniform(log a, log b) — 학습률·가중치감소처럼 자릿수가 중요한 값
    ('uniform', a, b): 균등 분포,  ('choice', [..]): 목록 중 하나"""
    rng = np.random.default_rng(sample_seed)  # 학습 seed 와 분리 → 뽑힌 후보가 학습에 영향받지 않음
    out = []
    for _ in range(n):
        c = {}
        for key, spec in space.items():
            kind = spec[0]
            if kind == "log":
                c[key] = float(10 ** rng.uniform(np.log10(spec[1]), np.log10(spec[2])))
            elif kind == "uniform":
                c[key] = float(rng.uniform(spec[1], spec[2]))
            elif kind == "choice":
                c[key] = spec[1][rng.integers(len(spec[1]))]
            else:
                raise ValueError(f"{key}: 'log' / 'uniform' / 'choice' 중 하나여야 함")
        out.append(c)
    return out


def stage_candidates(stage, base):
    """experiments.py 의 단계 설정 → (후보 목록, 후보 이름). Randomized Search 면 무작위로 뽑는다."""
    if "space" in stage:
        cands = sample_space(stage["space"], stage["trials"], stage["sample_seed"])
        return cands, [f"t{i:02d}" for i in range(1, len(cands) + 1)]  # 실제 값은 csv 의 config 열
    return stage["candidates"], None


def run_stage(name, stage, baseline, base):
    b = baseline if stage.get("use_baseline") else base
    cands, labels = stage_candidates(stage, b)
    run_comparison(name, b, cands, stage["seeds"], stage["epochs"], labels)


# =====================================================================
# 3. 비교 분석 — csv 를 표·그래프로 정리하고 '어느 쪽이 좋은지' 판정
# =====================================================================
#   1순위 val 정확도 평균 (seed 평균)  — 높을수록 좋음
#   2순위 gap = train − val           — 작을수록 좋음 (오버피팅이 적음)
#   3순위 학습 시간
#   '비슷함': 최고와의 차이가 0.5%p 미만이거나 두 후보의 표준편차 합 이하 → 운으로도 날 수 있는 차이
#            → 이때는 더 단순하거나 빠른 쪽을 고른다
def read_rows(stage):
    path = RESULTS / f"{stage}.csv"
    if not path.exists():
        sys.exit(f"{path.relative_to(REPO)} 없음 → 먼저 python v2/experiments.py {stage}")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("train_acc", "val_acc", "gap", "sec"):
            r[k] = float(r[k])
        r["config"] = json.loads(r["config"])
        r["val_curve"] = [float(v) for v in r["val_curve"].split()]
    return rows


def summarize(rows):
    """후보(label)별로 seed 결과를 모아 평균·표준편차를 낸다. 입력 순서 유지."""
    groups = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r)
    out = []
    for label, rs in groups.items():
        val = np.array([r["val_acc"] for r in rs])
        n_ep = min(len(r["val_curve"]) for r in rs)
        out.append({
            "label": label,
            "n": len(rs),
            "val_mean": val.mean(),
            "val_std": val.std(ddof=1) if len(rs) > 1 else 0.0,
            "train_mean": np.mean([r["train_acc"] for r in rs]),
            "gap_mean": np.mean([r["gap"] for r in rs]),
            "sec_mean": np.mean([r["sec"] for r in rs]),
            "curve": np.mean([r["val_curve"][:n_ep] for r in rs], axis=0),
        })
    return out


def judge(summary):
    """최고 후보 대비 판정: ★ 최고 / 비슷함 / 낮음"""
    best = max(summary, key=lambda s: s["val_mean"])
    for s in summary:
        s["diff"] = best["val_mean"] - s["val_mean"]
        if s is best:
            s["verdict"] = "★ 최고"
        elif s["diff"] < max(NOISE, best["val_std"] + s["val_std"]):
            s["verdict"] = "비슷함"
        else:
            s["verdict"] = "낮음"
    return best


def write_summary(stage, summary, best):
    """순위 표(.md) — 개발일지·PPT 에 그대로 붙여 넣는다. '결론' 칸은 사람이 채움."""
    ranked = sorted(summary, key=lambda s: -s["val_mean"])
    lines = [f"## {stage}", "",
             "| 순위 | 후보 | val 평균 ± 표준편차 | train | gap | 시간(s) | 최고와 차이 | 판정 |",
             "|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(ranked, 1):
        lines.append(f"| {i} | `{s['label']}` | {s['val_mean']:.4f} ± {s['val_std']:.4f} (n={s['n']}) "
                     f"| {s['train_mean']:.4f} | {s['gap_mean']:.4f} | {s['sec_mean']:.0f} "
                     f"| {-s['diff'] * 100:+.2f}%p | {s['verdict']} |")
    similar = [s["label"] for s in ranked if s["verdict"] == "비슷함"]
    lines += ["", f"- 최고: `{best['label']}` (val {best['val_mean']:.4f})"]
    if similar:
        lines.append(f"- 최고와 비슷함(오차 범위): {', '.join(f'`{x}`' for x in similar)} "
                     "→ 이 중 더 단순/빠른 쪽을 골라도 근거가 됨")
    lines.append("- 결론(직접 작성): ")
    (RESULTS / f"{stage}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot_curves(stage, summary):
    """후보별 epoch–val 정확도 곡선 (seed 평균) — 학습 속도·오버피팅·실패 진단"""
    plt.figure(figsize=(7, 4.5))
    for s in summary:
        plt.plot(np.arange(len(s["curve"])), s["curve"], marker="o", markersize=3,
                 label=f"{s['label']} ({s['val_mean']:.4f})")
    plt.xlabel("epoch (0 = 학습 직후)")
    plt.ylabel("val accuracy (seed 평균, 1,000장)")
    plt.title(f"{stage}: 학습 곡선")
    plt.legend(fontsize=7, loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(RESULTS / f"{stage}_curves.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_bar(stage, summary):
    """후보별 val 정확도 평균 ± 표준편차 막대 — 차이가 오차보다 큰지 눈으로 확인"""
    ranked = sorted(summary, key=lambda s: s["val_mean"])
    plt.figure(figsize=(7, 0.45 * len(ranked) + 1.5))
    colors = ["tab:orange" if s["verdict"] == "★ 최고" else "tab:blue" for s in ranked]
    plt.barh([s["label"] for s in ranked], [s["val_mean"] for s in ranked],
             xerr=[s["val_std"] for s in ranked], color=colors, capsize=3)
    lo = min(s["val_mean"] for s in ranked)
    plt.xlim(max(0.0, lo - 0.03), min(1.0, max(s["val_mean"] for s in ranked) + 0.02))
    plt.xlabel("val accuracy (평균 ± 표준편차, 12,000장)")
    plt.title(f"{stage}: 후보 비교")
    plt.tick_params(axis="y", labelsize=7)
    plt.savefig(RESULTS / f"{stage}_bar.png", dpi=120, bbox_inches="tight")
    plt.close()


def plot_scatter(stage, rows):
    """Randomized Search: 'x축 = 탐색한 값, y축 = val 정확도' 산점도 → 좋은 범위를 찾는다 (교재 그림 6-24 방식)"""
    keys = [k for k in rows[0]["config"] if len({json.dumps(r["config"][k]) for r in rows}) > 1]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 4), squeeze=False)
    val = np.array([r["val_acc"] for r in rows])
    top = val >= np.sort(val)[-5] if len(val) >= 5 else np.ones_like(val, bool)
    for ax, k in zip(axes[0], keys):
        x = np.array([r["config"][k] for r in rows], dtype=float)
        ax.scatter(x[~top], val[~top], s=15, alpha=0.6, label="나머지")
        ax.scatter(x[top], val[top], s=30, color="tab:red", label="상위 5개")
        if k in LOG_KEYS:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))  # 1e-04 형식
        ax.set_xlabel(k)
        ax.set_ylabel("val accuracy")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"{stage}: 탐색 값 vs val 정확도 (빨간 점이 모인 범위로 좁히기)")
    fig.savefig(RESULTS / f"{stage}_scatter.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("\n상위 5개 시도의 값 범위 → 다음 라운드 space 후보:")
    for k in keys:
        x = np.array([r["config"][k] for r in rows], dtype=float)[top]
        print(f"  {k}: {x.min():.3g} ~ {x.max():.3g}")


def analyze(stage):
    rows = read_rows(stage)
    summary = summarize(rows)
    best = judge(summary)
    write_summary(stage, summary, best)
    plot_curves(stage, summary)
    plot_bar(stage, summary)
    is_search = stage.startswith("4_random_search")
    if is_search:
        plot_scatter(stage, rows)
    print(f"\n저장: v2/results/{stage}_summary.md, _curves.png, _bar.png" + (", _scatter.png" if is_search else ""))


def progress():
    """단계별 최고 val 정확도를 이어 그려 '베이스라인 → 최종' 향상 과정을 한눈에 (발표 결론용)"""
    stages = sorted(p.stem for p in RESULTS.glob("*.csv"))
    if not stages:
        sys.exit("v2/results/ 에 실험 기록(csv)이 없음")
    lines = ["| 단계 | 최고 후보 | val 평균 ± 표준편차 | 베이스라인 대비 |", "|---|---|---|---|"]
    names, means, stds, base = [], [], [], None
    for st in stages:
        summary = summarize(read_rows(st))
        best = judge(summary)
        base = best["val_mean"] if base is None else base  # 이름순 첫 단계 = 0_baseline
        names.append(st)
        means.append(best["val_mean"])
        stds.append(best["val_std"])
        lines.append(f"| {st} | `{best['label']}` | {best['val_mean']:.4f} ± {best['val_std']:.4f} "
                     f"| {(best['val_mean'] - base) * 100:+.2f}%p |")
    final = RESULTS / "final.json"
    if final.exists():
        f = json.loads(final.read_text(encoding="utf-8"))
        lines.append(f"| final | 최종 모델 | val {f['val_acc']} / **test {f['test_acc']:.4f}** | |")
    (RESULTS / "progress.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plt.figure(figsize=(8, 4))
    plt.errorbar(range(len(names)), means, yerr=stds, marker="o", capsize=3)
    plt.xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
    plt.ylabel("단계별 최고 val accuracy")
    plt.title("단계별 향상 (0_baseline 대비)")
    plt.grid(alpha=0.3)
    plt.savefig(RESULTS / "progress.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("\n저장: v2/results/progress.md, progress.png")


# =====================================================================
# 4. 최종 모델 · 제출 확인
# =====================================================================
def run_final(base, final):
    """최종 학습 → test 한 번 평가 → network_TeamN.pkl 저장 (안내문: test 는 성능평가 때만)"""
    cfg = {**base, **final["OVERRIDE"]}
    x_train, t_train, x_val, t_val = load_train_val()
    if final["USE_FULL_TRAIN"]:
        x_train = np.concatenate([x_train, x_val])
        t_train = np.concatenate([t_train, t_val])
        x_val = t_val = None

    print(f"최종 학습: {len(x_train)}장, epoch {final['EPOCHS']}, 설정 {cfg}")
    network, res = train(cfg, x_train, t_train, x_val, t_val, final["EPOCHS"], final["SEED"])
    print(f"train {res['train_acc']:.4f}" + (f"  val {res['val_acc']:.4f}" if res["val_acc"] is not None else ""))

    x_test, t_test = load_test()  # 최종 모델에서 한 번만 (결과를 보고 다시 튜닝하지 않는다)
    test_acc = network.accuracy(x_test, t_test)
    print(f"test {test_acc:.4f}  (10,000장)")

    out = COMP / f"network_Team{final['TEAM_NO']}.pkl"
    with open(out, "wb") as f:
        pickle.dump(network, f, protocol=4)  # protocol 4: 구버전 파이썬(3.4+)에서도 열림
    print(f"저장: {out.relative_to(REPO)}  ({out.stat().st_size / 1e6:.1f} MB)")

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "final.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "epochs": final["EPOCHS"], "seed": final["SEED"],
                   "full_train": final["USE_FULL_TRAIN"], "train_acc": res["train_acc"],
                   "val_acc": res["val_acc"], "test_acc": test_acc,
                   "val_curve": res["val_curve"]}, f, ensure_ascii=False, indent=2)
    print("다음: python v2/experiments.py check")


# 교수님 PC 재현: 우리 코드(lib 등)를 전혀 import 하지 않은 새 파이썬에서, Competition 폴더 기준으로 pkl 을 연다
CHECK_CODE = r'''
import os, sys, pickle
import numpy as np
repo, comp, team = sys.argv[1], sys.argv[2], sys.argv[3]
os.chdir(comp)                 # 교수님 코드처럼 Competition 폴더에서 실행
sys.path.insert(0, repo)       # 교수님 PC 의 '신경망/' 폴더 (common/ 이 있는 곳)

name = f"network_Team{team}.pkl"
if not os.path.exists(name):
    sys.exit(f"{name} 없음 → 먼저 python v2/experiments.py final")
network = pickle.load(open(name, "rb"))
n_affine = sum(1 for k in network.layers if k.startswith("Affine"))
print(f"[OK] pkl 열림: {type(network).__module__}.{type(network).__name__}")
print(f"     은닉층 {network.hidden_size_list} → Affine {n_affine}층 " + ("(6층 이하 OK)" if n_affine <= 6 else "⚠ 6층 초과"))
if type(network).__name__ not in ("MultiLayerNet", "MultiLayerNetExtend"):
    print("⚠ 안내문: MultiLayerNet 또는 MultiLayerNetExtend 객체여야 함")

if not os.path.exists("test_data.pkl"):
    sys.exit("[대기] test_data.pkl 없음 → 게시판에서 받아 Neural_Net/Competition/ 에 넣고 다시 실행")
obj = pickle.load(open("test_data.pkl", "rb"))
items = list(obj.values()) if isinstance(obj, dict) else list(obj) if isinstance(obj, (tuple, list)) else []
arrays = [a for a in items if isinstance(a, np.ndarray)]
x = next((a for a in arrays if a.ndim >= 2), None)
t = next((a for a in arrays if x is not None and a is not x and len(a) == len(x)), None)
print(f"test_data.pkl 구조: {type(obj).__name__}" + (f" keys={list(obj)}" if isinstance(obj, dict) else ""))
if x is None or t is None:
    sys.exit("⚠ 이미지/레이블 배열을 자동으로 못 찾음 → 구조를 보고 형식을 팀에 공유")
print(f"     이미지 {x.shape} {x.dtype}  값 범위 {x.min():.3f} ~ {x.max():.3f}")
print(f"     레이블 {t.shape} {t.dtype}")
if x.max() > 1.0:
    print("⚠ 이미지가 0~255 범위 → 우리 모델은 0~1 로 학습됨. lib.NORMALIZE 를 False 로 바꿔 다시 학습하거나 교수님께 형식 확인")
print(f"[결과] accuracy {network.accuracy(x.reshape(len(x), -1), t):.4f}  ({len(x)}장)")
if os.path.exists("Competition_Code_NeuralNet.py"):
    print("교수님 코드로도 확인: cd Neural_Net/Competition && python Competition_Code_NeuralNet.py")
'''


def run_check(team_no):
    """안내문: Neural_net\\Competition 폴더에서 실행 / 제출은 pkl 하나 → 교수님 PC 와 같은 조건으로 확인"""
    subprocess.run([sys.executable, "-c", CHECK_CODE, str(REPO), str(COMP), str(team_no)])


# =====================================================================
# 5. 명령 처리
# =====================================================================
def main(argv, baseline, base, stages, final):
    usage = ("사용법: python v2/experiments.py <단계 | list | analyze <단계|all> | final | check>\n"
             "단계: " + ", ".join(stages))
    if not argv or argv[0] in ("list", "help", "-h"):
        print(usage)
    elif argv[0] == "analyze":
        if len(argv) < 2:
            sys.exit(usage)
        progress() if argv[1] == "all" else analyze(argv[1])
    elif argv[0] == "final":
        run_final(base, final)
    elif argv[0] == "check":
        run_check(final["TEAM_NO"])
    elif argv[0] in stages:
        run_stage(argv[0], stages[argv[0]], baseline, base)
    else:
        sys.exit(f"모르는 명령/단계: {argv[0]}\n{usage}")
