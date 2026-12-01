"""全結合ネット(MLP) と CNN を、パラメータ数をほぼそろえて比べる。

使い方: python exercises/04_mlp_vs_cnn.py
テスト画像を上下左右にずらしたとき、精度がどれだけ落ちるかも調べる。
ずらした画像は学習に使わない。
"""
import argparse
import time

from _common import count_params, save_figure

import matplotlib.pyplot as plt
import numpy as np
from common.multi_layer_net import MultiLayerNet
from common.optimizer import Adam
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet

BATCH = 100
SHIFTS = [0, 1, 2, 3, 4]

p = argparse.ArgumentParser(description="MLP と CNN の比較")
p.add_argument("--epochs", type=int, default=20, help="エポック数")
p.add_argument("--train-size", type=int, default=5000, help="100の倍数、最大60000")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
if args.epochs < 1 or args.seed < 0:
    p.error("--epochs は1以上、--seed は0以上にしてください")
if not BATCH <= args.train_size <= 60000 or args.train_size % BATCH:
    p.error("--train-size は100〜60000 の、100の倍数にしてください")


def shift(x, dy, dx):
    """画像を動かし、空いた部分を0（背景）で埋める。"""
    out = np.zeros_like(x)
    h, w = x.shape[2:]
    out[:, :, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        x[:, :, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def train(network, x, t):
    optimizer = Adam(lr=0.001)
    rng = np.random.default_rng(args.seed)  # どちらのネットも同じミニバッチの順番にする
    for _ in range(args.epochs * len(x) // BATCH):
        idx = rng.choice(len(x), BATCH)
        optimizer.update(network.params, network.gradient(x[idx], t[idx]))


(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)
x_train, t_train = x_train[:args.train_size], t_train[:args.train_size]
x_test, t_test = x_test[:2000], t_test[:2000]

np.random.seed(args.seed)
networks = {
    "MLP": (MultiLayerNet(784, [545], 10), lambda x: x.reshape(len(x), -1)),
    "CNN": (SimpleConvNet(), lambda x: x),
}

results = {}
for name, (network, prepare) in networks.items():
    start = time.perf_counter()
    train(network, prepare(x_train), t_train)
    seconds = time.perf_counter() - start
    acc = []
    for s in SHIFTS:
        moves = [(0, 0)] if s == 0 else [(s, 0), (-s, 0), (0, s), (0, -s)]
        acc.append(np.mean([network.accuracy(prepare(shift(x_test, *m)), t_test) for m in moves]))
    results[name] = acc
    print(f"{name}: パラメータ {count_params(network):,}  学習 {seconds:.1f}秒")

print("\nMLP = 全結合ネット（4・5章で学んだ、Affine 層を重ねたもの）")
print("テスト精度（2000枚。ずらした場合は上下左右4方向の平均）")
print("ずらした量  " + "".join(f"{s}px".rjust(8) for s in SHIFTS))
for name, acc in results.items():
    print(f"{name:<11} " + "".join(f"{a:8.3f}" for a in acc))

fig, ax = plt.subplots(figsize=(6, 4))
for (name, acc), marker in zip(results.items(), "so"):
    ax.plot(SHIFTS, acc, marker=marker, label=name)
ax.set(xlabel="shift (pixels)", ylabel="test accuracy", ylim=(0, 1.02), xticks=SHIFTS)
ax.legend()
save_figure(fig, "04_mlp_vs_cnn.png")
