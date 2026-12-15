# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "matplotlib"]
# ///
"""CNN を MNIST で学習し、損失のグラフと、途中の重みを保存する。

使い方: python exercises/01_train.py [--epochs 5]
モデルは『ゼロから作る Deep Learning』7章の SimpleConvNet（公式コードそのまま）。
保存するもの:
  outputs/01_loss.png               損失と精度のグラフ
  outputs/snapshots/<名前>.pkl       学習前・途中・最後の重み（02_show_results.py で使う）
  outputs/snapshots/history.json     損失と精度の記録
"""
import argparse
import json
import time

from _common import OUTPUTS, save_figure

import matplotlib.pyplot as plt
import numpy as np
from common.optimizer import Adam
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet

BATCH = 100
SNAP_DIR = OUTPUTS / "snapshots"

p = argparse.ArgumentParser(description="CNN を学習し、途中の重みを保存する")
p.add_argument("--epochs", type=int, default=5, help="エポック数")
p.add_argument("--mid-iter", type=int, default=100,
               help="「途中」として重みを保存する更新回数")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

np.random.seed(args.seed)
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)
network = SimpleConvNet(input_dim=(1, 28, 28),
                        conv_param={"filter_num": 30, "filter_size": 5, "pad": 0, "stride": 1},
                        hidden_size=100, output_size=10, weight_init_std=0.01)
optimizer = Adam(lr=0.001)

iters_per_epoch = len(x_train) // BATCH
max_iter = iters_per_epoch * args.epochs
SNAP_DIR.mkdir(parents=True, exist_ok=True)


def snapshot(name, it):
    network.save_params(str(SNAP_DIR / f"{name}.pkl"))
    print(f"  重みを保存: outputs/snapshots/{name}.pkl（更新 {it} 回目）")


def evaluate():
    """訓練・テストから 1,000 枚ずつ選んで精度を測る（公式の Trainer と同じ考え方）。"""
    return (float(network.accuracy(x_train[:1000], t_train[:1000])),
            float(network.accuracy(x_test[:1000], t_test[:1000])))


print(f"訓練データ {len(x_train)} 枚、{args.epochs} エポック（更新 {max_iter} 回）")
snapshot("0_init", 0)
loss_list, acc_list = [], []
start = time.time()
for it in range(1, max_iter + 1):
    idx = np.random.choice(len(x_train), BATCH)
    grads = network.gradient(x_train[idx], t_train[idx])
    optimizer.update(network.params, grads)
    loss_list.append(float(network.loss(x_train[idx], t_train[idx])))

    if it == args.mid_iter:
        snapshot("1_mid", it)
    if it % iters_per_epoch == 0:
        epoch = it // iters_per_epoch
        train_acc, test_acc = evaluate()
        acc_list.append({"epoch": epoch, "train": train_acc, "test": test_acc})
        print(f"エポック {epoch}/{args.epochs}  損失 {np.mean(loss_list[-iters_per_epoch:]):.4f}  "
              f"訓練の精度 {train_acc:.3f}  テストの精度 {test_acc:.3f}  "
              f"経過 {time.time() - start:.0f} 秒")
snapshot("2_final", max_iter)

final_acc = float(network.accuracy(x_test, t_test))
print(f"\nテストデータ全部（{len(x_test)} 枚）での精度: {final_acc:.4f}")
with open(SNAP_DIR / "history.json", "w") as f:
    json.dump({"loss": loss_list, "acc": acc_list, "test_acc": final_acc,
               "mid_iter": args.mid_iter, "max_iter": max_iter}, f)

# 損失と精度のグラフ（コンテナに日本語のフォントが無いので、図の文字は英語）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(np.arange(1, max_iter + 1), loss_list, lw=0.5, alpha=0.4, label="each mini-batch")
w = 50
if len(loss_list) >= w:
    smooth = np.convolve(loss_list, np.ones(w) / w, mode="valid")
    ax1.plot(np.arange(w, max_iter + 1), smooth, lw=1.5, label=f"moving average ({w})")
ax1.axvline(args.mid_iter, color="gray", ls="--", lw=1, label="snapshot: mid")
ax1.set_xlabel("iteration")
ax1.set_ylabel("loss")
ax1.set_title("training loss")
ax1.legend()
epochs = [a["epoch"] for a in acc_list]
ax2.plot(epochs, [a["train"] for a in acc_list], marker="o", label="train")
ax2.plot(epochs, [a["test"] for a in acc_list], marker="s", label="test")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
low = min([0.9] + [a["test"] for a in acc_list] + [a["train"] for a in acc_list])
ax2.set_ylim(max(0.0, low - 0.02), 1.0)
ax2.set_xticks(epochs)
ax2.set_title("accuracy (1,000 images each)")
ax2.legend()
save_figure(fig, "01_loss.png")
print("学習が終わりました。")
