# coding: utf-8
"""
[exp08] 최종 모델 파라미터 극대화 탐색 (3차 반복)
- 기준 모델: Adam, ReLU, He 초기화, USE_BATCHNORM=False, USE_DROPOUT=True (새 기법 추가 없음)
- 현재 최고(exp07 / lr_low_25e4): [1024, 512, 128], lr=2.5e-4, wd=1.0e-5, do=0.24, ep=42 -> 3-seed val 0.9042 ± 0.0018
- 탐색 목표: 저학습률(1.4e-4~3.2e-4) + 맞춤 정규화(do 0.22~0.33, wd 2e-6~5e-5) + 장기 학습(55 ep)으로 최고 성능 탐색
- 데이터 원칙: SPLIT_SEED=0의 train(48,000) / val(12,000)만 사용하며 test(t10k)는 절대 사용하지 않음
- 실행: fashion/experiments 에서
    python minseoHan/exp08_final_push.py --stage stage1 --workers 6
    python minseoHan/exp08_final_push.py --stage stage2 --workers 6
"""
import os

# 멀티프로세싱 시 BLAS 스레드 과다 경합 방지 (numpy/matplotlib 임포트 전 설정 필수)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import ast
import csv
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 저장소 최상위(common, data) 및 experiments(team_common) 경로 등록
HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(HERE, ".."))
ROOT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (EXP_DIR, ROOT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
import team_common as S


# ===== exp07 최고 모델 기준값 =====
EXP07_CHAMPION = {
    "name": "exp07_champ_25e4",
    "hidden_list": [1024, 512, 128],
    "lr": 2.5e-4,
    "weight_decay": 1.0e-5,
    "dropout_ratio": 0.24,
    "batch_size": 128,
    "opt_dict": {"beta1": 0.9, "beta2": 0.999},
}
VALID_BATCH_SIZES = {64, 100, 128, 192, 200, 240}
MAX_PARAM_COUNT = 1_550_000

_WORKER_DATA = None


def _init_worker():
    """각 워커 프로세스가 시작될 때 train/val 데이터를 1회만 로드해 캐시한다."""
    global _WORKER_DATA
    _WORKER_DATA = S.load_train_val(quick=False)


def _count_params(hidden):
    """MultiLayerNetExtend(784 -> hidden -> 10)의 총 파라미터 수를 계산한다."""
    dims = [784] + list(hidden) + [10]
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def _run_trial(job):
    """단일 실험 설정을 학습하고 최종 full train/val 정확도와 곡선을 반환한다."""
    global _WORKER_DATA
    if _WORKER_DATA is None:
        _WORKER_DATA = S.load_train_val(quick=False)
    x_train, t_train, x_val, t_val = _WORKER_DATA

    hidden = list(job["hidden"])
    S.check_layers(hidden)
    batch_size = int(job["batch_size"])
    if x_train.shape[0] % batch_size != 0:
        raise ValueError("train_size(%d)를 나누지 못하는 batch_size: %d" % (x_train.shape[0], batch_size))

    lr = float(job["lr"])
    weight_decay = float(job["weight_decay"])
    dropout_ratio = float(job["dropout_ratio"])
    optimizer_param = dict(job["optimizer_param"])
    epochs = int(job["epochs"])
    seed = int(job["seed"])
    eval_sample = job.get("eval_sample", 2000)

    # final_save.py와 동일한 모델·옵티마이저 구성 (BN=False, Dropout=True, ReLU, He, Adam)
    np.random.seed(seed)
    network = MultiLayerNetExtend(
        input_size=784,
        hidden_size_list=hidden,
        output_size=10,
        activation="relu",
        weight_init_std="he",
        weight_decay_lambda=weight_decay,
        use_dropout=True,
        dropout_ration=dropout_ratio,
        use_batchnorm=False,
    )
    opt_param = {"lr": lr}
    opt_param.update(optimizer_param)
    trainer = Trainer(
        network, x_train, t_train, x_val, t_val,
        epochs=epochs,
        mini_batch_size=batch_size,
        optimizer="adam",
        optimizer_param=opt_param,
        evaluate_sample_num_per_epoch=eval_sample,
        verbose=False,
    )

    t0 = time.time()
    trainer.train()
    train_acc = float(network.accuracy(x_train, t_train))
    val_acc = float(network.accuracy(x_val, t_val))
    sec = time.time() - t0

    val_curve = [float(v) for v in trainer.test_acc_list] + [val_acc]
    train_curve = [float(v) for v in trainer.train_acc_list] + [train_acc]

    return {
        "name": job["name"],
        "stage": job["stage"],
        "round": job.get("round", ""),
        "hidden": str(hidden),
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout_ratio": round(dropout_ratio, 4),
        "batch_size": batch_size,
        "optimizer_param": str(optimizer_param),
        "epochs": epochs,
        "seed": seed,
        "param_count": _count_params(hidden),
        "train_acc": round(train_acc, 4),
        "val_acc": round(val_acc, 4),
        "gap": round(train_acc - val_acc, 4),
        "sec": round(sec, 1),
        "val_curve": " ".join("%.4f" % v for v in val_curve),
        "train_curve": " ".join("%.4f" % v for v in train_curve),
    }


def _run_jobs_parallel(jobs, workers):
    """작업 목록을 ProcessPoolExecutor로 병렬 실행하고 완료 즉시 출력한다."""
    for j in jobs:
        S.check_layers(j["hidden"])
        if _count_params(j["hidden"]) > MAX_PARAM_COUNT:
            raise ValueError("파라미터 수 상한 초과: %s (%d)" % (j["hidden"], _count_params(j["hidden"])))
        if j["batch_size"] not in VALID_BATCH_SIZES:
            raise ValueError("허용되지 않은 batch_size: %s" % j["batch_size"])

    results_by_idx = {}
    t_stage = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as executor:
        future_to_idx = {executor.submit(_run_trial, job): idx for idx, job in enumerate(jobs)}
        done_cnt = 0
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            row = fut.result()
            results_by_idx[idx] = row
            done_cnt += 1
            print(
                "[%2d/%2d] %-18s | val=%.4f train=%.4f gap=%.4f | "
                "hidden=%s lr=%.2e wd=%.2e do=%.3f ep=%d seed=%d (%.1fs)"
                % (
                    done_cnt, len(jobs), row["name"], row["val_acc"], row["train_acc"], row["gap"],
                    row["hidden"], row["lr"], row["weight_decay"], row["dropout_ratio"],
                    row["epochs"], row["seed"], row["sec"],
                ),
                flush=True,
            )
    print("단계 총 소요 시간: %.1fs" % (time.time() - t_stage), flush=True)
    return [results_by_idx[i] for i in range(len(jobs))]


def _read_csv_rows(filename):
    """minseoHan 결과 폴더의 exp08 CSV를 읽어 숫자 필드를 파싱한다."""
    path = os.path.join(S.RESULT_DIR, "minseoHan", filename)
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("lr", "weight_decay", "dropout_ratio", "train_acc", "val_acc", "gap", "sec"):
                r[k] = float(r[k])
            for k in ("batch_size", "epochs", "seed", "param_count"):
                r[k] = int(r[k])
            r["hidden_list"] = ast.literal_eval(r["hidden"])
            r["opt_dict"] = ast.literal_eval(r["optimizer_param"])
            rows.append(r)
    return rows


def _plot_bars(rows, title, filename):
    """Stage 1 후보별 최종 val_acc / train_acc 비교 막대그래프를 저장한다."""
    labels = [r["name"] for r in rows]
    vals = [r["val_acc"] for r in rows]
    trains = [r["train_acc"] for r in rows]
    x = np.arange(len(labels))
    w = 0.38

    plt.figure(figsize=(13, 5))
    plt.bar(x - w / 2, vals, width=w, label="val acc")
    plt.bar(x + w / 2, trains, width=w, label="train acc", alpha=0.65)
    plt.axhline(0.9042, color="red", linestyle="--", linewidth=1, label="exp07 3-seed val (0.9042)")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylim(0.89, 0.98)
    plt.ylabel("accuracy")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    S.save_fig(filename)
    plt.close()


def run_stage1(workers):
    """Stage 1: 저학습률 격자(6) + 구조(2) + 좁은 랜덤(4) = 12 configs x 36 epochs (seed=0)."""
    print("\n=== exp08 Stage 1: 저학습률 · 정규화 · 구조 집중 탐색 (12 configs x 36 epochs) ===", flush=True)
    opt = {"beta1": 0.9, "beta2": 0.999}
    specs = [
        # Wave 1: [1024, 512, 128] 저학습률·정규화 정밀 격자
        ("lr_18e4_do24", [1024, 512, 128], 1.8e-4, 1.0e-5, 0.24),
        ("lr_20e4_do26", [1024, 512, 128], 2.0e-4, 1.0e-5, 0.26),
        ("lr_22e4_do28", [1024, 512, 128], 2.2e-4, 1.5e-5, 0.28),
        ("lr_25e4_do28", [1024, 512, 128], 2.5e-4, 1.0e-5, 0.28),
        ("lr_25e4_wd3e6", [1024, 512, 128], 2.5e-4, 3.0e-6, 0.26),
        ("lr_25e4_wd3e5", [1024, 512, 128], 2.5e-4, 3.0e-5, 0.24),
        # Wave 2: 구조 프로브 2종 + 좁은 랜덤 4종
        ("arch_256_lowlr", [1024, 512, 256], 2.2e-4, 1.0e-5, 0.26),
        ("arch_64_lowlr", [1024, 512, 64], 2.5e-4, 1.0e-5, 0.24),
    ]

    np.random.seed(808)
    for i in range(4):
        lr = 10 ** np.random.uniform(-3.85, -3.50)
        wd = 10 ** np.random.uniform(-5.7, -4.3)
        do_r = float(np.random.uniform(0.22, 0.33))
        specs.append(("e8_r%02d" % (i + 1), [1024, 512, 128], lr, wd, do_r))

    jobs = [{
        "name": name,
        "stage": "exp08_stage1",
        "round": 1,
        "hidden": hidden,
        "lr": lr,
        "weight_decay": wd,
        "dropout_ratio": do,
        "batch_size": 128,
        "optimizer_param": opt,
        "epochs": 36,
        "seed": 0,
        "eval_sample": 2000,
    } for name, hidden, lr, wd, do in specs]

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_08_stage1.csv", rows)
    _plot_bars(rows, "exp08 Stage 1: Low-LR & Regularization Sweep (36 ep, seed=0)", "minseoHan_08_stage1.png")

    ranked = sorted(rows, key=lambda r: r["val_acc"], reverse=True)
    print("\n--- exp08 Stage 1 순위 (36 ep, seed=0) ---")
    for i, r in enumerate(ranked, 1):
        print("%2d. %-16s | val=%.4f train=%.4f gap=%.4f | hidden=%s lr=%.3e wd=%.3e do=%.4f"
              % (i, r["name"], r["val_acc"], r["train_acc"], r["gap"], r["hidden"], r["lr"], r["weight_decay"], r["dropout_ratio"]))
    return rows


def _is_distinct(a, b):
    """두 후보 설정이 하이퍼파라미터/구조상 의미 있게 구분되는지 판별한다."""
    same_arch = a["hidden_list"] == b["hidden_list"]
    close_lr = abs(np.log10(a["lr"]) - np.log10(b["lr"])) < 0.05
    close_wd = abs(np.log10(a["weight_decay"]) - np.log10(b["weight_decay"])) < 0.25
    close_do = abs(a["dropout_ratio"] - b["dropout_ratio"]) < 0.02
    return not (same_arch and close_lr and close_wd and close_do)


def run_stage2(workers):
    """Stage 2: Top-2 후보를 seed 0, 1, 2 × 55 epoch 전체 val(12,000)로 장기 검증한다."""
    print("\n=== exp08 Stage 2: Top-2 후보 55-Epoch 3-Seed 정밀 검증 (full val=12,000) ===", flush=True)
    s1_rows = sorted(_read_csv_rows("minseoHan_08_stage1.csv"), key=lambda r: r["val_acc"], reverse=True)

    cand1 = s1_rows[0]
    cand2 = None
    for r in s1_rows[1:]:
        if r["val_acc"] >= 0.9040 and _is_distinct(cand1, r):
            cand2 = r
            break
    if cand2 is None:
        cand2 = dict(EXP07_CHAMPION)
        # 만약 cand1 자체가 exp07과 거의 동일하면 두 번째 distinct 후보로 대체
        if not _is_distinct(cand1, cand2):
            for r in s1_rows[1:]:
                if _is_distinct(cand1, r):
                    cand2 = r
                    break

    candidates = [cand1, cand2]
    jobs = []
    for idx, c in enumerate(candidates, 1):
        print(
            "후보 %d (%s): hidden=%s, lr=%.4e, wd=%.4e, do=%.4f, opt=%s"
            % (idx, c["name"], c["hidden_list"], c["lr"], c["weight_decay"], c["dropout_ratio"], c["opt_dict"]),
            flush=True,
        )
        for seed in S.SEEDS:
            jobs.append({
                "name": "e8_c%d_s%d" % (idx, seed),
                "stage": "exp08_stage2_cand%d" % idx,
                "round": idx,
                "hidden": c["hidden_list"],
                "lr": c["lr"],
                "weight_decay": c["weight_decay"],
                "dropout_ratio": c["dropout_ratio"],
                "batch_size": 128,
                "optimizer_param": c["opt_dict"],
                "epochs": 55,
                "seed": seed,
                "eval_sample": None,
            })

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_08_stage2_confirm.csv", rows)

    curves = {}
    print("\n--- exp08 Stage 2 결과 요약 (exp07 최고: 42ep val 0.9042 ± 0.0018) ---")
    for idx in range(1, len(candidates) + 1):
        sub = [r for r in rows if r["round"] == idx]
        val_mat = np.array([S.curve(r["val_curve"]) for r in sub])
        train_mat = np.array([S.curve(r["train_curve"]) for r in sub])
        mean_val = val_mat.mean(axis=0)
        std_val = val_mat.std(axis=0, ddof=1)
        mean_train = train_mat.mean(axis=0)

        best_ep = int(np.argmax(mean_val[1:]) + 1)
        smooth_scores = []
        for ep in range(1, len(mean_val)):
            lo = max(1, ep - 1)
            hi = min(len(mean_val), ep + 2)
            smooth_scores.append((float(mean_val[lo:hi].mean()), ep))
        stable_ep = max(smooth_scores)[1]

        print(
            "\n[후보 %d] ep55: val %.4f ± %.4f (gap %.4f) | best ep=%d: %.4f ± %.4f | 3ep안정 ep=%d: %.4f ± %.4f"
            % (
                idx, float(mean_val[-1]), float(std_val[-1]), float(mean_train[-1] - mean_val[-1]),
                best_ep, float(mean_val[best_ep]), float(std_val[best_ep]),
                stable_ep, float(mean_val[stable_ep]), float(std_val[stable_ep]),
            )
        )
        for ep in range(30, len(mean_val)):
            print(
                "  ep %2d: val=%.4f ± %.4f (seeds: %.4f, %.4f, %.4f) | train=%.4f gap=%.4f"
                % (ep, mean_val[ep], std_val[ep], val_mat[0, ep], val_mat[1, ep], val_mat[2, ep],
                   mean_train[ep], mean_train[ep] - mean_val[ep])
            )
        curves["cand%d_mean" % idx] = (mean_val.tolist(), mean_train.tolist())

    S.plot_curves(curves, "exp08 Stage 2: 55-Epoch 3-Seed Confirmation", "minseoHan_08_stage2_confirm.png")
    plt.close("all")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="exp08 final push parameter tuning")
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.stage == "stage1":
        run_stage1(args.workers)
    elif args.stage == "stage2":
        run_stage2(args.workers)
