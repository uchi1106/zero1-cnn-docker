"""条件を変えて CNN を学習する。

使い方:
  python exercises/03_train.py
  python exercises/03_train.py --lr 0.1
  python exercises/03_train.py --filters 10 --filter-size 3
結果は outputs/ に条件名つきで保存され、条件が違えば上書きされない。
"""
import argparse
import json
import time

from _common import OUTPUTS, count_params, save_figure

import matplotlib.pyplot as plt
import numpy as np
from common.trainer import Trainer
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet

BATCH = 100

p = argparse.ArgumentParser(description="条件を変えて CNN を学習する")
p.add_argument("--epochs", type=int, default=5, help="エポック数")
p.add_argument("--train-size", type=int, default=5000, help="訓練データの枚数 (100の倍数、最大60000)")
p.add_argument("--filters", type=int, default=30, help="フィルタの枚数")
p.add_argument("--filter-size", type=int, default=5, choices=[3, 5, 7],
               help="フィルタの1辺。偶数だと畳み込み後の 28-size+1 が奇数になり、2x2 で割り切れない")
p.add_argument("--lr", type=float, default=0.001, help="学習率")
p.add_argument("--optimizer", default="adam", choices=["sgd", "momentum", "adagrad", "adam"])
p.add_argument("--seed", type=int, default=0, help="乱数の種（同じ値なら同じ条件を再現しやすい）")
args = p.parse_args()
if args.epochs < 1 or args.filters < 1 or args.lr <= 0 or args.seed < 0:
    p.error("--epochs と --filters は1以上、--lr は0より大きい値、--seed は0以上にしてください")
if not BATCH <= args.train_size <= 60000 or args.train_size % BATCH:
    p.error("--train-size は100〜60000 の、100の倍数にしてください")

np.random.seed(args.seed)
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)
x_train, t_train = x_train[:args.train_size], t_train[:args.train_size]

network = SimpleConvNet(
    conv_param={"filter_num": args.filters, "filter_size": args.filter_size, "pad": 0, "stride": 1})
# 精度はこのスクリプト側でエポックの終わりに測るので、Trainer 内の評価は最小限にする
trainer = Trainer(network, x_train, t_train, x_test, t_test, epochs=args.epochs,
                  mini_batch_size=BATCH, optimizer=args.optimizer,
                  optimizer_param={"lr": args.lr},
                  evaluate_sample_num_per_epoch=BATCH, verbose=False)

steps = args.train_size // BATCH
print(f"パラメータ数 {count_params(network):,} / 更新回数 {steps} x {args.epochs} = {steps * args.epochs}")
train_acc, test_acc = [], []
start = time.perf_counter()
for epoch in range(1, args.epochs + 1):
    for _ in range(steps):
        trainer.train_step()
    # 途中経過は、それぞれ先頭1000枚までで測る
    train_acc.append(float(network.accuracy(x_train[:1000], t_train[:1000])))
    test_acc.append(float(network.accuracy(x_test[:1000], t_test[:1000])))
    loss = np.mean(trainer.train_loss_list[-steps:])
    print(f"epoch {epoch:>3}  loss {loss:.4f}  train {train_acc[-1]:.3f}  test {test_acc[-1]:.3f}")
seconds = time.perf_counter() - start
final = float(network.accuracy(x_test, t_test))
print(f"\n最終テスト精度 (10000枚): {final:.4f}   学習時間: {seconds:.1f}秒")

name = (f"03_f{args.filters}_s{args.filter_size}_lr{args.lr:g}_{args.optimizer}"
        f"_n{args.train_size}_e{args.epochs}_seed{args.seed}")
network.save_params(str(OUTPUTS / f"{name}.pkl"))
(OUTPUTS / f"{name}.json").write_text(json.dumps(
    {**vars(args), "params": count_params(network), "final_test_acc": final,
     "seconds": round(seconds, 1), "train_acc": train_acc, "test_acc": test_acc}, indent=2))

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
a.plot(trainer.train_loss_list)
a.set(xlabel="iteration", ylabel="loss", title="training loss")
epochs = range(1, args.epochs + 1)
b.plot(epochs, train_acc, marker="o", label="train")
b.plot(epochs, test_acc, marker="s", label="test")
b.set(xlabel="epoch", ylabel="accuracy", ylim=(0, 1.02), title="accuracy (up to 1000 images)")
b.legend(loc="lower right")
fig.suptitle(name, fontsize=9)
fig.tight_layout()
save_figure(fig, f"{name}.png")
print(f"重みと条件を保存: outputs/{name}.pkl / .json")
