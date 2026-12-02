# coding: utf-8
"""
[exp06] 최종 모델(final_save.py) 파라미터 전용 튜닝 스크립트
- 기준 모델: Adam, ReLU, He 초기화, USE_BATCHNORM=False, USE_DROPOUT=True (BN/새 기법 추가 없음)
- 튜닝 대상: HIDDEN(<=5은닉층), LR, WEIGHT_DECAY, DROPOUT_RATIO, BATCH_SIZE(48000 약수), OPTIMIZER_PARAM(beta1/beta2), EPOCHS
- 데이터 원칙: SPLIT_SEED=0의 train(48,000) / val(12,000)만 사용하며 test(t10k)는 절대 사용하지 않음
- 실행: fashion/experiments 에서
    python minseoHan/exp06_final_param_tuning.py --stage stage1
    python minseoHan/exp06_final_param_tuning.py --stage stage2_r1
    python minseoHan/exp06_final_param_tuning.py --stage stage2_r2
    python minseoHan/exp06_final_param_tuning.py --stage stage3
"""
import os

# 멀티프로세싱 시 BLAS 스레드 과다 경합 방지 (numpy/matplotlib 임포트 전 설정 필수)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import sys
import ast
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


# ===== 팀 기준(baseline) 설정: final_save.py 원본 =====
BASE_CONFIG = {
    "hidden": [1024, 512, 256],
    "lr": 0.000391,
    "weight_decay": 3.21e-05,
    "dropout_ratio": 0.3,
    "batch_size": 128,
    "optimizer_param": {"beta1": 0.9, "beta2": 0.999},
}
VALID_BATCH_SIZES = {64, 100, 128, 192, 200, 240}  # 48,000을 정확히 나누는 배치 크기만 허용 (Trainer.iter_per_epoch 정수 보장)
MAX_PARAM_COUNT = 1_550_000                        # pkl <= 25MB 유지를 위한 파라미터 수 상한

# 워커 프로세스 전역 캐시 (Windows spawn 방식에서 배열 피클링 최소화)
_WORKER_DATA = None


def _init_worker():
    """각 워커 프로세스가 시작될 때 train/val 데이터를 1회만 로드해 캐시한다."""
    global _WORKER_DATA
    _WORKER_DATA = S.load_train_val(quick=False)


def _count_params(hidden):
    """MultiLayerNetExtend(784 -> hidden -> 10)의 가중치·편향 총 파라미터 수를 계산한다."""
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

    # final_save.py와 완전히 동일한 모델·옵티마이저 초기화 (BN=False, Dropout=True, ReLU, He, Adam)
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
    """작업 목록을 ProcessPoolExecutor로 병렬 실행하고 완료 즉시 로그를 출력한다."""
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
                "[%2d/%2d] %-24s | val=%.4f train=%.4f gap=%.4f | "
                "hidden=%s lr=%.2e wd=%.2e do=%.3f bs=%d ep=%d seed=%d (%.1fs)"
                % (
                    done_cnt, len(jobs), row["name"], row["val_acc"], row["train_acc"], row["gap"],
                    row["hidden"], row["lr"], row["weight_decay"], row["dropout_ratio"],
                    row["batch_size"], row["epochs"], row["seed"], row["sec"],
                ),
                flush=True,
            )
    print("단계 총 소요 시간: %.1fs" % (time.time() - t_stage), flush=True)
    return [results_by_idx[i] for i in range(len(jobs))]


def _read_exp06_csv(filename):
    """exp06 형식의 결과 CSV를 읽어 숫자 필드를 변환한다."""
    path = os.path.join(S.RESULT_DIR, "minseoHan", filename)
    rows = []
    import csv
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
    """Stage 1 설정별 최종 val_acc / train_acc 비교 막대그래프를 저장한다."""
    labels = [r["name"] for r in rows]
    vals = [r["val_acc"] for r in rows]
    trains = [r["train_acc"] for r in rows]
    x = np.arange(len(labels))
    w = 0.38

    plt.figure(figsize=(12, 5))
    plt.bar(x - w / 2, vals, width=w, label="val acc")
    plt.bar(x + w / 2, trains, width=w, label="train acc", alpha=0.65)
    plt.axhline(0.9006, color="red", linestyle="--", linewidth=1, label="baseline 3-seed val (0.9006)")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylim(0.86, 0.98)
    plt.ylabel("accuracy")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    S.save_fig(filename)
    plt.close()


def run_stage1(workers):
    """Stage 1: 구조(6개) + 배치 크기·Adam beta·드롭아웃(6개) 스크리닝 (seed=0)."""
    print("\n=== Stage 1: 구조 · 배치 · Adam beta · 드롭아웃 스크리닝 ===", flush=True)
    jobs = []
    # Wave 1: 구조 비교 (15 epoch, 기준 하이퍼파라미터 고정)
    arch_candidates = [
        ("arch_1024_512_256", [1024, 512, 256]),
        ("arch_1024_512", [1024, 512]),
        ("arch_1024_512_128", [1024, 512, 128]),
        ("arch_768_512_256", [768, 512, 256]),
        ("arch_768_512_256_128", [768, 512, 256, 128]),
        ("arch_1024_512_256_128", [1024, 512, 256, 128]),
    ]
    for name, hidden in arch_candidates:
        jobs.append({
            "name": name, "stage": "stage1_arch", "round": 1,
            "hidden": hidden,
            "lr": BASE_CONFIG["lr"],
            "weight_decay": BASE_CONFIG["weight_decay"],
            "dropout_ratio": BASE_CONFIG["dropout_ratio"],
            "batch_size": BASE_CONFIG["batch_size"],
            "optimizer_param": BASE_CONFIG["optimizer_param"],
            "epochs": 15, "seed": 0, "eval_sample": 2000,
        })

    # Wave 2: 배치 크기, Adam beta1/beta2, 드롭아웃 미세 조정
    sweep_candidates = [
        ("batch_64", 64, BASE_CONFIG["optimizer_param"], BASE_CONFIG["dropout_ratio"], 12),
        ("batch_100", 100, BASE_CONFIG["optimizer_param"], BASE_CONFIG["dropout_ratio"], 15),
        ("batch_200", 200, BASE_CONFIG["optimizer_param"], BASE_CONFIG["dropout_ratio"], 15),
        ("beta_99", BASE_CONFIG["batch_size"], {"beta1": 0.9, "beta2": 0.99}, BASE_CONFIG["dropout_ratio"], 15),
        ("beta_85", BASE_CONFIG["batch_size"], {"beta1": 0.85, "beta2": 0.999}, BASE_CONFIG["dropout_ratio"], 15),
        ("do_025", BASE_CONFIG["batch_size"], BASE_CONFIG["optimizer_param"], 0.25, 15),
    ]
    for name, bs, opt_p, do_r, ep in sweep_candidates:
        jobs.append({
            "name": name, "stage": "stage1_sweep", "round": 1,
            "hidden": BASE_CONFIG["hidden"],
            "lr": BASE_CONFIG["lr"],
            "weight_decay": BASE_CONFIG["weight_decay"],
            "dropout_ratio": do_r,
            "batch_size": bs,
            "optimizer_param": opt_p,
            "epochs": ep, "seed": 0, "eval_sample": 2000,
        })

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_06_stage1.csv", rows)
    _plot_bars(rows, "exp06 Stage 1: Architecture & Batch/Beta/Dropout Screening (seed=0)", "minseoHan_06_stage1.png")

    ranked = sorted(rows, key=lambda r: r["val_acc"], reverse=True)
    print("\n--- Stage 1 순위 (val_acc 내림차순) ---")
    for i, r in enumerate(ranked, 1):
        print("%2d. %-24s | val=%.4f (gap=%.4f) | hidden=%s bs=%d opt=%s do=%.2f"
              % (i, r["name"], r["val_acc"], r["gap"], r["hidden"], r["batch_size"], r["optimizer_param"], r["dropout_ratio"]))
    return rows


def _pick_stage2_base_from_stage1():
    """Stage 1 결과에서 Stage 2에 사용할 상위 구조(1~2개)와 배치/beta 기준을 자동 선택한다."""
    rows = _read_exp06_csv("minseoHan_06_stage1.csv")
    arch_rows = sorted([r for r in rows if r["stage"] == "stage1_arch"], key=lambda r: r["val_acc"], reverse=True)
    base_arch = arch_rows[0]
    hiddens = [base_arch["hidden_list"]]
    if len(arch_rows) > 1 and (base_arch["val_acc"] - arch_rows[1]["val_acc"]) <= 0.0020:
        hiddens.append(arch_rows[1]["hidden_list"])

    # 기준선([1024,512,256], bs=128, beta=(0.9,0.999), do=0.3) 대비 +0.0015 이상 개선 시에만 배치/beta 변경
    baseline_row = [r for r in arch_rows if r["name"] == "arch_1024_512_256"][0]
    sweep_rows = [r for r in rows if r["stage"] == "stage1_sweep"]
    best_bs = BASE_CONFIG["batch_size"]
    best_opt = dict(BASE_CONFIG["optimizer_param"])

    bs_rows = [r for r in sweep_rows if r["name"].startswith("batch_")]
    if bs_rows:
        top_bs = max(bs_rows, key=lambda r: r["val_acc"])
        if top_bs["val_acc"] - baseline_row["val_acc"] >= 0.0015:
            best_bs = top_bs["batch_size"]

    beta_rows = [r for r in sweep_rows if r["name"].startswith("beta_")]
    if beta_rows:
        top_beta = max(beta_rows, key=lambda r: r["val_acc"])
        if top_beta["val_acc"] - baseline_row["val_acc"] >= 0.0015:
            best_opt = dict(top_beta["opt_dict"])

    print("Stage 1 자동 선택 → hiddens=%s, batch_size=%d, optimizer_param=%s" % (hiddens, best_bs, best_opt), flush=True)
    return hiddens, best_bs, best_opt


def run_stage2_r1(workers):
    """Stage 2 Round 1: 넓은 범위 Randomized Search (12 trials x 8 epochs, seed=0)."""
    print("\n=== Stage 2 Round 1: Randomized Search (12 trials x 8 epochs) ===", flush=True)
    hiddens, best_bs, best_opt = _pick_stage2_base_from_stage1()

    np.random.seed(106)
    jobs = []
    for i in range(12):
        hidden = hiddens[i % len(hiddens)]
        lr = 10 ** np.random.uniform(-3.7, -2.7)
        wd = 10 ** np.random.uniform(-6.5, -3.5)
        do_r = float(np.random.uniform(0.15, 0.45))
        jobs.append({
            "name": "r1_t%02d" % (i + 1), "stage": "stage2_r1", "round": 1,
            "hidden": hidden, "lr": lr, "weight_decay": wd, "dropout_ratio": do_r,
            "batch_size": best_bs, "optimizer_param": best_opt,
            "epochs": 8, "seed": 0, "eval_sample": 2000,
        })

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_06_stage2_r1.csv", rows)
    S.plot_random(rows, "exp06 Stage 2 Round 1 (12 trials x 8 ep)", "minseoHan_06_stage2_r1")
    plt.close("all")

    S.print_top(rows, k=5)
    top = sorted(rows, key=lambda r: r["val_acc"], reverse=True)[:4]
    dos = [r["dropout_ratio"] for r in top]
    print("Top-4 dropout 범위: %.3f ~ %.3f" % (min(dos), max(dos)), flush=True)
    return rows


def run_stage2_r2(workers):
    """Stage 2 Round 2: Round 1 Top-4 범위로 좁혀 정밀 Randomized Search (6 trials x 18 epochs, seed=0)."""
    print("\n=== Stage 2 Round 2: 범위 축소 정밀 탐색 (6 trials x 18 epochs) ===", flush=True)
    r1_rows = _read_exp06_csv("minseoHan_06_stage2_r1.csv")
    top4 = sorted(r1_rows, key=lambda r: r["val_acc"], reverse=True)[:4]

    lr_lo = max(-4.0, np.log10(min(r["lr"] for r in top4)) - 0.05)
    lr_hi = min(-2.5, np.log10(max(r["lr"] for r in top4)) + 0.05)
    wd_lo = max(-7.0, np.log10(min(r["weight_decay"] for r in top4)) - 0.05)
    wd_hi = min(-3.0, np.log10(max(r["weight_decay"] for r in top4)) + 0.05)
    do_lo = max(0.10, min(r["dropout_ratio"] for r in top4) - 0.03)
    do_hi = min(0.50, max(r["dropout_ratio"] for r in top4) + 0.03)

    # Top-4에서 우세한 hidden과 batch/opt 유지
    best_hidden = top4[0]["hidden_list"]
    best_bs = top4[0]["batch_size"]
    best_opt = dict(top4[0]["opt_dict"])
    print(
        "좁힌 범위 → hidden=%s, bs=%d, opt=%s, log10(lr)=(%.2f, %.2f), log10(wd)=(%.2f, %.2f), do=(%.3f, %.3f)"
        % (best_hidden, best_bs, best_opt, lr_lo, lr_hi, wd_lo, wd_hi, do_lo, do_hi),
        flush=True,
    )

    np.random.seed(206)
    jobs = []
    for i in range(6):
        lr = 10 ** np.random.uniform(lr_lo, lr_hi)
        wd = 10 ** np.random.uniform(wd_lo, wd_hi)
        do_r = float(np.random.uniform(do_lo, do_hi))
        jobs.append({
            "name": "r2_t%02d" % (i + 1), "stage": "stage2_r2", "round": 2,
            "hidden": best_hidden, "lr": lr, "weight_decay": wd, "dropout_ratio": do_r,
            "batch_size": best_bs, "optimizer_param": best_opt,
            "epochs": 18, "seed": 0, "eval_sample": 2000,
        })

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_06_stage2_r2.csv", rows)
    S.plot_random(rows, "exp06 Stage 2 Round 2 (6 trials x 18 ep)", "minseoHan_06_stage2_r2", graph_draw_num=6, col_num=3)
    plt.close("all")

    # Stage 1 + Stage 2 R1 + Stage 2 R2 통합 상위 5개 출력
    s1_rows = _read_exp06_csv("minseoHan_06_stage1.csv")
    all_rows = s1_rows + r1_rows + rows
    top5 = sorted(all_rows, key=lambda r: r["val_acc"], reverse=True)[:5]
    print("\n--- Stage 1 + 2 통합 Top-5 (seed=0) ---")
    for i, r in enumerate(top5, 1):
        print("%d. %-18s | val=%.4f gap=%.4f | hidden=%s lr=%.3e wd=%.3e do=%.3f bs=%d opt=%s ep=%d"
              % (i, r["name"], r["val_acc"], r["gap"], r["hidden"], r["lr"], r["weight_decay"],
                 r["dropout_ratio"], r["batch_size"], r["optimizer_param"], r["epochs"]))
    return rows


def _select_top2_for_stage3():
    """Stage 2 R2(및 Stage 1 중 우위 후보)에서 서로 구분되는 Top-2 후보를 선정한다."""
    r2_rows = _read_exp06_csv("minseoHan_06_stage2_r2.csv")
    s1_rows = _read_exp06_csv("minseoHan_06_stage1.csv")
    pool = sorted(r2_rows + s1_rows, key=lambda r: r["val_acc"], reverse=True)

    selected = []
    seen_sig = set()
    for r in pool:
        sig = (
            tuple(r["hidden_list"]),
            round(r["lr"], 6),
            round(r["weight_decay"], 8),
            round(r["dropout_ratio"], 2),
            r["batch_size"],
            tuple(sorted(r["opt_dict"].items())),
        )
        if sig in seen_sig:
            continue
        # 두 번째 후보는 첫 번째와 하이퍼파라미터/구조가 의미 있게 다른 후보 선택
        if selected:
            first = selected[0]
            same_arch = first["hidden_list"] == r["hidden_list"]
            close_lr = abs(np.log10(first["lr"]) - np.log10(r["lr"])) < 0.08
            close_do = abs(first["dropout_ratio"] - r["dropout_ratio"]) < 0.03
            if same_arch and close_lr and close_do and first["batch_size"] == r["batch_size"] and first["opt_dict"] == r["opt_dict"]:
                continue
        seen_sig.add(sig)
        selected.append(r)
        if len(selected) == 2:
            break
    return selected


def run_stage3(workers):
    """Stage 3: Top-2 후보를 seed 0, 1, 2 × 32 epoch 전체 val(12,000)로 정밀 검증한다."""
    print("\n=== Stage 3: Top-2 후보 3-Seed 정밀 검증 (32 epochs, full val=12,000) ===", flush=True)
    candidates = _select_top2_for_stage3()
    jobs = []
    for idx, c in enumerate(candidates, 1):
        print(
            "후보 %d (%s): hidden=%s, lr=%.4e, wd=%.4e, do=%.3f, bs=%d, opt=%s"
            % (idx, c["name"], c["hidden_list"], c["lr"], c["weight_decay"],
               c["dropout_ratio"], c["batch_size"], c["opt_dict"]),
            flush=True,
        )
        for seed in S.SEEDS:
            jobs.append({
                "name": "cand%d_s%d" % (idx, seed),
                "stage": "stage3_cand%d" % idx,
                "round": idx,
                "hidden": c["hidden_list"],
                "lr": c["lr"],
                "weight_decay": c["weight_decay"],
                "dropout_ratio": c["dropout_ratio"],
                "batch_size": c["batch_size"],
                "optimizer_param": c["opt_dict"],
                "epochs": 32,
                "seed": seed,
                "eval_sample": None,
            })

    rows = _run_jobs_parallel(jobs, workers)
    S.save_csv("minseoHan_06_stage3_confirm.csv", rows)

    curves = {}
    print("\n--- Stage 3 결과 요약 (팀 기준선: 30ep val 0.9006 ± 0.0008, 27ep peak 0.9016) ---")
    for idx in range(1, len(candidates) + 1):
        sub = [r for r in rows if r["round"] == idx]
        val_mat = np.array([S.curve(r["val_curve"]) for r in sub])      # shape (3, 33)
        train_mat = np.array([S.curve(r["train_curve"]) for r in sub])  # shape (3, 33)
        mean_val = val_mat.mean(axis=0)
        std_val = val_mat.std(axis=0, ddof=1)
        mean_train = train_mat.mean(axis=0)

        # epoch 1..32 중 3-epoch 이동평균으로 안정성과 피크를 함께 확인
        best_ep = int(np.argmax(mean_val[1:]) + 1)
        smooth_scores = []
        for ep in range(1, len(mean_val)):
            lo = max(1, ep - 1)
            hi = min(len(mean_val), ep + 2)
            smooth_scores.append((float(mean_val[lo:hi].mean()), ep))
        stable_ep = max(smooth_scores)[1]

        final_mean = float(mean_val[-1])
        final_std = float(std_val[-1])
        final_gap = float(mean_train[-1] - mean_val[-1])

        print(
            "후보 %d | ep32: val %.4f ± %.4f (gap %.4f) | best ep=%d: %.4f ± %.4f | 3ep안정 ep=%d: %.4f ± %.4f"
            % (
                idx, final_mean, final_std, final_gap,
                best_ep, float(mean_val[best_ep]), float(std_val[best_ep]),
                stable_ep, float(mean_val[stable_ep]), float(std_val[stable_ep]),
            )
        )
        curves["cand%d_mean" % idx] = (mean_val.tolist(), mean_train.tolist())

    S.plot_curves(curves, "exp06 Stage 3: 3-Seed Confirmation (32 epochs)", "minseoHan_06_stage3_confirm.png")
    plt.close("all")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="exp06 final_save.py parameter tuning")
    parser.add_argument("--stage", choices=["stage1", "stage2_r1", "stage2_r2", "stage3"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.stage == "stage1":
        run_stage1(args.workers)
    elif args.stage == "stage2_r1":
        run_stage2_r1(args.workers)
    elif args.stage == "stage2_r2":
        run_stage2_r2(args.workers)
    elif args.stage == "stage3":
        run_stage3(args.workers)
