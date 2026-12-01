"""環境確認。MNIST を用意し、画像を1枚の図に保存する。

使い方: python exercises/00_check_env.py
"""
import platform

from _common import save_figure

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from dataset.mnist import load_mnist

print(f"Python     : {platform.python_version()}")
print(f"OS         : {platform.system()} ({platform.machine()})")
print(f"NumPy      : {np.__version__}")
print(f"Matplotlib : {matplotlib.__version__}")

print("\nMNIST を読み込みます（初回のみダウンロード、約11MB）")
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)
print(f"訓練データ: {x_train.shape}  テストデータ: {x_test.shape}")
print("shape の意味: (枚数, チャンネル数, 高さ, 幅)")

fig, axes = plt.subplots(2, 5, figsize=(8, 3.6))
for ax, image, label in zip(axes.flat, x_train, t_train):
    ax.imshow(image[0], cmap="gray_r")
    ax.set_title(f"label: {label}")
    ax.axis("off")
save_figure(fig, "00_mnist.png")
print("\n環境は正常です。")
