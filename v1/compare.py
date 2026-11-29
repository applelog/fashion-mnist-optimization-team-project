HIDDEN = [100, 100, 100, 100]
ACTIVATION = "relu"

OPTIMIZER = "sgd"
WEIGHT_INIT = "he"
USE_BATCHNORM = False
USE_DROPOUT = False

LR = 0.01
WEIGHT_DECAY = 0
DROPOUT_RATIO = 0.5
BATCH_SIZE = 100
EPOCHS = 20

CANDIDATES = [
    {"OPTIMIZER": "sgd", "LR": 0.01},
    {"OPTIMIZER": "momentum", "LR": 0.01},
    {"OPTIMIZER": "adagrad", "LR": 0.01},
    {"OPTIMIZER": "adam", "LR": 0.001},
]

SEED = 42
VAL_RATIO = 0.2
EVAL_SAMPLES = 1000
RESULT_NAME = "B_optimizer"


import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from baseline import REPO, NN, load_data, split_train_val, MultiLayerNetExtend, Trainer, np, plt


def train_one(cfg, x_train, t_train, x_val, t_val):
    np.random.seed(SEED)

    network = MultiLayerNetExtend(
        input_size=784,
        hidden_size_list=cfg["HIDDEN"],
        output_size=10,
        activation=cfg["ACTIVATION"],
        weight_init_std=cfg["WEIGHT_INIT"],
        weight_decay_lambda=cfg["WEIGHT_DECAY"],
        use_dropout=cfg["USE_DROPOUT"],
        dropout_ration=cfg["DROPOUT_RATIO"],
        use_batchnorm=cfg["USE_BATCHNORM"],
    )

    trainer = Trainer(
        network, x_train, t_train, x_val, t_val,
        epochs=cfg["EPOCHS"],
        mini_batch_size=cfg["BATCH_SIZE"],
        optimizer=cfg["OPTIMIZER"],
        optimizer_param={"lr": cfg["LR"]},
        evaluate_sample_num_per_epoch=EVAL_SAMPLES,
        verbose=False,
    )

    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    train_acc = network.accuracy(x_train, t_train)
    val_acc = network.accuracy(x_val, t_val)
    return trainer.test_acc_list, train_acc, val_acc, elapsed


def main():
    x, t = load_data()
    x_train, t_train, x_val, t_val = split_train_val(x, t, VAL_RATIO, SEED)
    print(f"train {x_train.shape}  val {x_val.shape}")

    defaults = {
        "HIDDEN": HIDDEN,
        "ACTIVATION": ACTIVATION,
        "OPTIMIZER": OPTIMIZER,
        "WEIGHT_INIT": WEIGHT_INIT,
        "USE_BATCHNORM": USE_BATCHNORM,
        "USE_DROPOUT": USE_DROPOUT,
        "LR": LR,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "DROPOUT_RATIO": DROPOUT_RATIO,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
    }

    results = []
    for change in CANDIDATES:
        cfg = {**defaults, **change}
        label = "  ".join(f"{k}={v}" for k, v in change.items())
        print(f"[{len(results) + 1}/{len(CANDIDATES)}] training {label} ...", flush=True)

        val_curve, train_acc, val_acc, elapsed = train_one(cfg, x_train, t_train, x_val, t_val)
        results.append((label, train_acc, val_acc, elapsed))
        print(f"{label:40s} train {train_acc:.4f}  val {val_acc:.4f}  gap {train_acc - val_acc:.4f}  {elapsed:.1f}s")

        plt.plot(np.arange(len(val_curve)), val_curve, marker="o", markersize=3, label=f"{label}  ({val_acc:.4f})")

    best = max(results, key=lambda r: r[2])
    print(f"best: {best[0]}  val {best[2]:.4f}")

    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    plt.xlabel("epoch")
    plt.ylabel(f"val accuracy (first {EVAL_SAMPLES} samples)")
    plt.ylim(0, 1.0)
    plt.title(f"{RESULT_NAME}: best {best[0]} ({best[2]:.4f})")
    plt.legend(loc="lower right", fontsize=8)
    out = results_dir / f"{RESULT_NAME}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
