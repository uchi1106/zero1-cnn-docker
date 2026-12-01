"""画像1枚を CNN に流し、各層でデータの形がどう変わるかを見る。

使い方: python exercises/02_forward_shapes.py [--index 0]
公式が配布している学習済みの重み（ch07/params.pkl）を使う。
"""
import argparse

from _common import BOOK, count_params, save_figure

import matplotlib.pyplot as plt
import numpy as np
from common.functions import softmax
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet

parser = argparse.ArgumentParser(description="各層の shape と特徴マップを見る")
parser.add_argument("--index", type=int, default=0, help="テスト画像の番号 (0〜9999)")
args = parser.parse_args()
if not 0 <= args.index < 10000:
    parser.error("--index は 0〜9999 で指定してください")

_, (x_test, t_test) = load_mnist(flatten=False)
network = SimpleConvNet()
network.load_params(str(BOOK / "ch07" / "params.pkl"))

NOTES = {
    "Conv1": "(28 + 2*0 - 5) / 1 + 1 = 24、フィルタ30枚なので30チャンネル",
    "Relu1": "負の値を0にする。形は変わらない",
    "Pool1": "2x2 の最大値だけ残すので、高さと幅が半分",
    "Affine1": "30*12*12 = 4320 個に平らにして、100個へ",
    "Relu2": "負の値を0にする。形は変わらない",
    "Affine2": "100個から、数字0〜9のスコア10個へ",
}

x = x_test[args.index:args.index + 1]
print("データの形は (枚数, チャンネル数, 高さ, 幅)\n")
print(f"入力      {x.shape}")
maps = {}
for name, layer in network.layers.items():
    x = layer.forward(x)
    n = layer.W.size + layer.b.size if hasattr(layer, "W") else 0
    print(f"{name:<9} {str(x.shape):<18} パラメータ {n:>7,}  {NOTES[name]}")
    maps[name] = x
print(f"\nパラメータ合計: {count_params(network):,}")

prob = softmax(x)[0]
print("\nSoftmax 後の確率")
for digit, p in enumerate(prob):
    print(f"  {digit}: {p:6.1%} {'#' * int(p * 40)}")
print(f"予測: {np.argmax(prob)}  正解: {t_test[args.index]}")

rows = [("Conv1", "conv"), ("Relu1", "relu"), ("Pool1", "pool")]
fig, axes = plt.subplots(3, 9, figsize=(12, 4.4))
for r, (key, title) in enumerate(rows):
    axes[r, 0].imshow(x_test[args.index, 0], cmap="gray_r")
    axes[r, 0].set_title(f"input ({title} row)", fontsize=8)
    for c in range(8):
        axes[r, c + 1].imshow(maps[key][0, c], cmap="gray_r")
        axes[r, c + 1].set_title(f"{title} #{c}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
save_figure(fig, f"02_feature_maps_{args.index}.png")
