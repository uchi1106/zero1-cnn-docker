"""自分で書いた数字を、03_train.py で学習した CNN に予測させる。

使い方:
  1. 数字を1つだけ大きく書いた画像を my_digits/ に入れる（PNG か JPEG）
  2. python exercises/05_my_digit.py my_digits/ファイル名.png
白い紙に濃い色でも、黒い背景に白い文字でもよい。
"""
import argparse
import json
from pathlib import Path

from _common import OUTPUTS, save_figure

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from common.functions import softmax
from simple_convnet import SimpleConvNet


def preprocess(path):
    """MNIST と同じ形（黒背景に白文字、28x28、中央寄せ）にそろえる。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:  # 透明な部分は白い紙とみなす
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("L")
        im.thumbnail((400, 400))
        a = np.asarray(im, dtype=float)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    background = np.median(border)
    a = background - a if background > 127 else a - background  # 背景を0、文字を正の値に
    a = np.clip(a, 0, None)
    if a.max() < 30:
        raise ValueError("文字が見つかりません。背景との差がはっきりした画像にしてください")
    a = a / a.max()
    a[a < 0.35] = 0  # 紙の影などの薄い部分を消す
    ys, xs = np.nonzero(a)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = 20 / max(a.shape)
    size = (max(1, round(a.shape[1] * scale)), max(1, round(a.shape[0] * scale)))
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize(
        size, Image.Resampling.LANCZOS), dtype=float) / 255
    small /= small.max()
    h, w = small.shape
    cy, cx = [np.sum(g * small) / small.sum() for g in np.indices(small.shape)]
    top = int(np.clip(round(13.5 - cy), 0, 28 - h))  # 重心を中央に合わせる
    left = int(np.clip(round(13.5 - cx), 0, 28 - w))
    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top:top + h, left:left + w] = small
    return canvas


p = argparse.ArgumentParser(description="自分の手書き数字を予測する")
p.add_argument("image", type=Path, help="画像ファイル")
p.add_argument("--run", type=Path, help="使う学習結果の .json（省略時は最後に学習したもの）")
args = p.parse_args()

runs = sorted(OUTPUTS.glob("03_*.json"), key=lambda f: f.stat().st_mtime)
run = args.run or (runs[-1] if runs else None)
if run is None:
    p.error("学習結果がありません。先に python exercises/03_train.py を実行してください")
if not run.is_file() or not run.with_suffix(".pkl").is_file():
    p.error(f"学習結果の .json と .pkl が見つかりません: {run}")
if not args.image.is_file():
    p.error(f"画像が見つかりません: {args.image}")

try:
    image = preprocess(args.image)
except (ValueError, UnidentifiedImageError) as e:
    p.error(f"画像を処理できません: {e}")

config = json.loads(run.read_text())
network = SimpleConvNet(conv_param={"filter_num": config["filters"],
                                    "filter_size": config["filter_size"], "pad": 0, "stride": 1})
network.load_params(str(run.with_suffix(".pkl")))
prob = softmax(network.predict(image[None, None]))[0]

print(f"使った学習結果: {run.name}")
for digit, value in enumerate(prob):
    print(f"  {digit}: {value:6.1%} {'#' * int(value * 40)}")
print(f"予測: {np.argmax(prob)}")

fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2))
a.imshow(image, cmap="gray")
a.set_title("what the CNN sees (28x28)")
a.axis("off")
b.bar(range(10), prob)
b.set(xticks=range(10), ylim=(0, 1), xlabel="digit", ylabel="probability")
save_figure(fig, f"05_{args.image.stem}.png")
