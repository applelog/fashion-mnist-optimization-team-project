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

SEED = 42
VAL_RATIO = 0.2
EVAL_SAMPLES = 1000
RESULT_NAME = "baseline"


import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NN = REPO / "Neural_Net"
sys.path[:0] = [str(REPO), str(NN)]

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import mnist_reader
from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer


def load_data():
    data_dir = NN / "data" / "fashion"
    x, t = mnist_reader.load_mnist(str(data_dir), kind="train")
    x = x.astype(np.float32) / 255.0
    t = t.astype(np.int64)
    return x, t


def split_train_val(x, t, val_ratio, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_val = int(len(x) * val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return x[train_idx], t[train_idx], x[val_idx], t[val_idx]


def main():
    np.random.seed(SEED)

    x, t = load_data()
    x_train, t_train, x_val, t_val = split_train_val(x, t, VAL_RATIO, SEED)
    print(f"train {x_train.shape}  val {x_val.shape}")

    network = MultiLayerNetExtend(
        input_size=784,
        hidden_size_list=HIDDEN,
        output_size=10,
        activation=ACTIVATION,
        weight_init_std=WEIGHT_INIT,
        weight_decay_lambda=WEIGHT_DECAY,
        use_dropout=USE_DROPOUT,
        dropout_ration=DROPOUT_RATIO,
        use_batchnorm=USE_BATCHNORM,
    )

    trainer = Trainer(
        network, x_train, t_train, x_val, t_val,
        epochs=EPOCHS,
        mini_batch_size=BATCH_SIZE,
        optimizer=OPTIMIZER,
        optimizer_param={"lr": LR},
        evaluate_sample_num_per_epoch=EVAL_SAMPLES,
        verbose=False,
    )

    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    train_acc = network.accuracy(x_train, t_train)
    val_acc = network.accuracy(x_val, t_val)

    print(f"layers {len(HIDDEN) + 1}  hidden {HIDDEN}  optimizer {OPTIMIZER}  lr {LR}  epochs {EPOCHS}")
    print(f"train acc {train_acc:.4f}  val acc {val_acc:.4f}  gap {train_acc - val_acc:.4f}")
    print(f"time {elapsed:.1f}s ({elapsed / EPOCHS:.1f}s/epoch)")

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    epochs = np.arange(len(trainer.train_acc_list))
    plt.plot(epochs, trainer.train_acc_list, marker="o", label="train")
    plt.plot(epochs, trainer.test_acc_list, marker="s", label="val")
    plt.xlabel("epoch")
    plt.ylabel(f"accuracy (first {EVAL_SAMPLES} samples)")
    plt.ylim(0, 1.0)
    plt.title(f"{RESULT_NAME}: val acc {val_acc:.4f}")
    plt.legend(loc="lower right")
    out = results_dir / f"{RESULT_NAME}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
