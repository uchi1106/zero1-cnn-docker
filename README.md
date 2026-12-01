# Docker で動かす CNN 実験

Docker の中で『ゼロから作る Deep Learning』の CNN を動かし、条件を変えて結果を説明するための教材です。コードを書く必要はありません。

```mermaid
flowchart LR
  A["手元のフォルダ<br>VS Code で開く"] <-->|"同じファイルが見える"| B["コンテナ<br>Python + NumPy"]
  B -->|"図・学習結果を保存"| C["outputs/<br>VS Code で画像を開く"]
```

## 1. 準備

必要なもの：Docker Desktop（起動しておく）、Git、VS Code。Windows の人は **WSL の Ubuntu** も使います。

> **Windows の人**：Docker Desktop の Settings → Resources → WSL Integration で Ubuntu を有効にします。以降のコマンドは Ubuntu のターミナルで、`/mnt/c/...` ではなく `~`（Linux 側）で実行してください。

```bash
git clone --recurse-submodules https://github.com/uchi1106/zero1-cnn-docker.git
cd zero1-cnn-docker
code .
```

ZIP でダウンロードすると公式コードが入りません。必ず `git clone` を使ってください。

VS Code が開いたら、メニューの「ターミナル → 新しいターミナル」を開き、次を実行します。Windows の人は、左下に `WSL: Ubuntu` と出ていることを確認してください。

```bash
./setup.sh                      # ファイルを書き込めるよう設定する（最初の1回）
docker compose build            # イメージを作る（最初の1回）
docker compose run --rm cnn bash   # コンテナに入る
```

行の先頭が `/work$` のような表示に変わればコンテナの中です。`exit` で出られます。**これ以降のコマンドは、すべてコンテナの中で実行します。**

```bash
python exercises/00_check_env.py
```

「環境は正常です。」と出て、`outputs/00_mnist.png` ができていれば準備完了です。

### 研究室サーバーを使う場合

自分のパソコンに Docker は不要です。接続先・ユーザー名・ポート番号は4年生に確認し、自分の公開鍵を登録してもらってください。

1. 手元の `~/.ssh/config` に接続先を書く。
   ```
   Host zemi-server
       HostName <接続先>
       Port <ポート番号>
       User <ユーザー名>
       IdentityFile ~/.ssh/id_ed25519
   ```
2. VS Code の拡張機能「Remote - SSH」で `zemi-server` に接続し、ターミナルを開く。
3. 自分専用の Docker（rootless Docker）を用意する。最初の1回だけ。
   ```bash
   dockerd-rootless-setuptool.sh install
   systemctl --user enable --now docker
   docker context use rootless
   docker run --rm hello-world     # メッセージが出れば成功
   ```
4. 上の手順と同じように `git clone` から進める。`code .` の代わりに、VS Code の「フォルダーを開く」で clone したフォルダを開く。

## 2. CNN を動かす

### 追加スクリプト

| コマンド | 分かること | 目安時間 |
|---|---|---|
| `python exercises/01_conv_by_hand.py` | 畳み込み・プーリングの順伝播と逆伝播 | 1秒 |
| `python exercises/02_forward_shapes.py` | 各層でデータの形がどう変わるか | 1秒 |
| `python exercises/03_train.py` | CNN の学習 | 25秒 |
| `python exercises/04_mlp_vs_cnn.py` | 全結合ネット（MLP）と CNN の違い | 1分10秒 |
| `python exercises/05_my_digit.py my_digits/画像名` | 自分の手書き数字の予測（任意） | 1秒 |

目安時間は Apple シリコンの Mac での実測です。PC によっては数倍かかります。研究室サーバーを6人で同時に使うと、`03` は約2分、`04` は約5分半でした。`03` は `--help` で変えられる条件を確認できます。

`05` は先に `03` を実行し、数字を1つ大きく書いた PNG か JPEG を `my_digits/` に入れてください。

### 公式コード

公式コードは、その章のフォルダに移動して実行します。

```bash
cd deep-learning-from-scratch/ch07
python gradient_check.py     # 逆伝播が数値微分とほぼ一致するか
python visualize_filter.py   # 学習前(_1)と学習後(_2)のフィルタ
python apply_filter.py       # 画像にフィルタをかけた結果
cd /work
```

CNN 本体は `ch07/simple_convnet.py`、各層は `common/layers.py` にあります。

任意：`ch08/misclassified_mnist.py` で、深い CNN が間違えた画像を見られます（約30秒）。CNN の精度をもっと上げたい人は、データを半分使う `python exercises/03_train.py --train-size 30000` を試してください（約2分）。全データの `ch07/train_convnet.py` は推定20分前後かかるので、必須ではありません。

## 3. 課題

各問について「**予想 → 実行 → 結果 → なぜそうなったか**」を自分の言葉で説明してください。

1. **順伝播・逆伝播**　`01` の出力と勾配を1か所ずつ、紙で計算して確かめる。
2. **フィルタ**　枚数やサイズを変えると、精度と時間はどう変わるか。
   ```bash
   python exercises/03_train.py
   python exercises/03_train.py --filters 5
   python exercises/03_train.py --filter-size 7
   ```
3. **学習率**　大きすぎる・小さすぎると、損失はどう動くか。
   ```bash
   python exercises/03_train.py --lr 0.00001
   python exercises/03_train.py --lr 0.01
   python exercises/03_train.py --lr 0.1
   ```
4. **過学習**　更新回数（250回）は同じまま訓練データを減らすと、train と test の差はどうなるか。
   ```bash
   python exercises/03_train.py --train-size 500 --epochs 50
   ```
5. **MLP と CNN**　パラメータ数がほぼ同じとき、精度と学習時間はどう違うか。画像をずらすとどうなるか。学習が短いと結論は変わるか。
   ```bash
   python exercises/04_mlp_vs_cnn.py
   python exercises/04_mlp_vs_cnn.py --epochs 5
   ```
   `04` の図は上書きされるので、数値を控えておいてください。
6. **フィルタの可視化**　`visualize_filter.py` の2枚を比べ、学習でフィルタがどう変わったか説明する。

## 4. 困ったとき

| 症状 | 対処 |
|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop を起動する。Windows は WSL Integration も確認 |
| 「公式コードが見つかりません」 | コンテナの外で `git submodule update --init` |
| `Permission denied`（Linux / WSL） | `./setup.sh` を実行し、コンテナに入り直す |
| 図が表示されない | 画面には出ません。`outputs/` の PNG を VS Code で開く |
| `No module named 'common'` など | 公式コードは、その章のフォルダに `cd` してから実行する |
| `params.pkl` を配布時の状態に戻したい | コンテナの外で `git -C deep-learning-from-scratch checkout -- ch07/params.pkl` |
| 学習がとても遅い | 他の重い処理を止める。`Ctrl+C` で中断し、`--train-size 1000` で試す |

解決しなければ、実行したコマンドとエラー全文を控えてゼミで相談してください。

## 出典とライセンス

- `deep-learning-from-scratch/` は、[公式リポジトリ](https://github.com/oreilly-japan/deep-learning-from-scratch)への参照（submodule）です。公式コードは MIT License、Copyright (c) 2016 Koki Saitoh です。
- それ以外のファイルは、このリポジトリの [LICENSE](LICENSE)（MIT License）に従います。
- MNIST は実行時に各自の環境へダウンロードされ、このリポジトリには含まれません。
- 本教材は書籍の著者・出版社とは関係のない、学習用の非公式教材です。
