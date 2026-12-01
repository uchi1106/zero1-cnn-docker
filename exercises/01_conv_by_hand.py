"""小さな行列で、畳み込みとプーリングの順伝播・逆伝播を確かめる。

使い方: python exercises/01_conv_by_hand.py
紙で計算してから実行し、答え合わせに使うのがおすすめ。
"""
import _common  # noqa: F401  公式コードを読み込めるようにする

import numpy as np
from common.gradient import numerical_gradient
from common.layers import Convolution, Pooling

X = np.array([[1, 0, 2, 1],
              [0, 1, 1, 0],
              [2, 1, 0, 1],
              [1, 0, 1, 2]], dtype=float)
W = np.array([[1, 0, -1],
              [0, 1, 0],
              [-1, 0, 1]], dtype=float)
B = 1.0


def check(name, a, b):
    ok = np.allclose(a, b, atol=1e-6)
    print(f"  {'一致' if ok else '不一致'}: {name}")
    if not ok:
        raise SystemExit("計算結果が一致しませんでした。")


print("=== 1. 畳み込みの順伝播 ===")
print(f"入力 X (4x4)\n{X}\nフィルタ W (3x3)\n{W}\nバイアス b = {B}\n")
out_size = X.shape[0] - W.shape[0] + 1
print(f"出力サイズ = (4 + 2*pad - 3) / stride + 1 = (4 + 0 - 3) / 1 + 1 = {out_size}\n")

out = np.zeros((out_size, out_size))
for i in range(out_size):
    for j in range(out_size):
        area = X[i:i + 3, j:j + 3]
        out[i, j] = np.sum(area * W) + B
        terms = " + ".join(f"({x:g}*{w:g})" for x, w in zip(area.flat, W.flat))
        print(f"out[{i},{j}] = {terms} + {B:g} = {out[i, j]:g}")
print(f"\n出力\n{out}")

conv = Convolution(W[None, None].copy(), np.array([B]))
check("for 文の計算 と 公式 Convolution", out, conv.forward(X[None, None])[0, 0])

print("\n=== 2. 畳み込みの逆伝播 ===")
D = np.array([[1, 0], [2, -1]], dtype=float)
print(f"後ろの層から届いた勾配 dout\n{D}\n")
print("各出力の計算に使った場所へ、dout を掛けて配り、重なった分を足す。")
dW, dX = np.zeros_like(W), np.zeros_like(X)
for i in range(out_size):
    for j in range(out_size):
        dW += D[i, j] * X[i:i + 3, j:j + 3]  # W の勾配: そのとき見ていた入力
        dX[i:i + 3, j:j + 3] += D[i, j] * W  # X の勾配: そのとき使った重み
db = D.sum()
print(f"dW\n{dW}\ndX\n{dX}\ndb = {db:g}")

dx_layer = conv.backward(D[None, None])
check("dW（公式 Convolution）", dW, conv.dW[0, 0])
check("dX（公式 Convolution）", dX, dx_layer[0, 0])
check("db（公式 Convolution）", db, conv.db)


def scalar_output(_):
    # dout を掛けて足すと1つの数になり、数値微分と比べられる
    return float(np.sum(conv.forward(X[None, None])[0, 0] * D))


check("dW（数値微分）", dW, numerical_gradient(scalar_output, conv.W)[0, 0])
check("dX（数値微分）", dX, numerical_gradient(scalar_output, X))
check("db（数値微分）", db, numerical_gradient(scalar_output, conv.b))

print("\n=== 3. Max プーリング ===")
P = np.array([[1, 3, 2, 0],
              [4, 2, 1, 5],
              [0, 1, 7, 2],
              [2, 6, 3, 1]], dtype=float)
pool = Pooling(pool_h=2, pool_w=2, stride=2)
pool_out = pool.forward(P[None, None])
print(f"入力\n{P}\n2x2 ごとの最大値\n{pool_out[0, 0]}")
pool_d = np.array([[10, 20], [30, 40]], dtype=float)
pool_dx = pool.backward(pool_d[None, None])[0, 0]
print(f"届いた勾配\n{pool_d}\n入力側の勾配（最大値だった場所だけに流れる）\n{pool_dx}")
check("勾配が流れた場所の数 = 4", np.count_nonzero(pool_dx), 4)
print("\nプーリング層に学習するパラメータはない。")
