# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "matplotlib"]
# ///
"""学習前・途中・最後の重みで、同じテスト画像を予測させ、判断の変化を図にする。

使い方: python exercises/02_show_results.py [--num 8]
先に 01_train.py を最後まで実行しておく。
保存するもの:
  outputs/02_predictions.png   選んだ画像と、3 つの時点での予測
"""
import argparse

from _common import OUTPUTS, save_figure

import matplotlib.pyplot as plt
import numpy as np
from common.functions import softmax
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet

SNAP_DIR = OUTPUTS / "snapshots"
STAGES = [("0_init", "before training"), ("1_mid", "middle"), ("2_final", "after training")]

p = argparse.ArgumentParser(description="3 つの時点の予測を並べる")
p.add_argument("--num", type=int, default=8, help="並べる画像の枚数")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

missing = [name for name, _ in STAGES if not (SNAP_DIR / f"{name}.pkl").exists()]
if missing:
    raise SystemExit("重みが見つかりません。先に python exercises/01_train.py を最後まで実行してください。")

_, (x_test, t_test) = load_mnist(flatten=False)
probs = {}
print("テストデータ全部での精度:")
for name, label in STAGES:
    network = SimpleConvNet()
    network.load_params(str(SNAP_DIR / f"{name}.pkl"))
    p_all = np.concatenate([softmax(network.predict(x_test[i:i + 500]))
                            for i in range(0, len(x_test), 500)])
    probs[name] = p_all
    print(f"  {label:16s} {np.mean(p_all.argmax(axis=1) == t_test):.4f}")

# 画像の選び方: 最後は正しく、途中までに判断が変わった画像を優先し、足りなければ乱数で足す
pred = {name: probs[name].argmax(axis=1) for name, _ in STAGES}
final_ok = pred["2_final"] == t_test
changed = (pred["0_init"] != pred["2_final"]) | (pred["1_mid"] != pred["2_final"])
rng = np.random.default_rng(args.seed)
first = rng.permutation(np.flatnonzero(final_ok & changed))
rest = rng.permutation(np.flatnonzero(~np.isin(np.arange(len(t_test)), first)))
picked = np.concatenate([first, rest])[:args.num]

# 行が時点、列が画像。緑は正解、赤は不正解
fig, axes = plt.subplots(len(STAGES), len(picked), figsize=(1.6 * len(picked), 2.1 * len(STAGES)))
for r, (name, label) in enumerate(STAGES):
    for c, i in enumerate(picked):
        ax = axes[r, c]
        ax.imshow(x_test[i, 0], cmap="gray_r")
        k = int(pred[name][i])
        ok = k == t_test[i]
        ax.set_title(f"pred {k} ({probs[name][i, k]:.0%})", fontsize=9,
                     color="green" if ok else "red")
        ax.set_xticks([])
        ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(label, fontsize=10)
        if r == len(STAGES) - 1:
            ax.set_xlabel(f"answer {t_test[i]}", fontsize=9)
fig.suptitle("How the model's decision changes during training (green: correct, red: wrong)")
fig.tight_layout()
save_figure(fig, "02_predictions.png")

print("\n選んだ画像の予測（正解 → 学習前 / 途中 / 最後）:")
for i in picked:
    row = " / ".join(f"{int(pred[n][i])}({probs[n][i, pred[n][i]]:.0%})" for n, _ in STAGES)
    print(f"  テスト {i:5d} 番: 正解 {t_test[i]} → {row}")
