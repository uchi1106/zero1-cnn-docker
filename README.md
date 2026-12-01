# Docker で動かす CNN 実験

Docker の中で『ゼロから作る Deep Learning』7章の CNN を学習させ、結果を自分の言葉で説明するための教材です。コードを書く必要はありません。

```mermaid
flowchart LR
  A["手元のフォルダ<br>VS Code で開く"] <-->|"同じファイルが見える"| B["コンテナ<br>Python + NumPy"]
  B -->|"図・学習結果を保存"| C["outputs/<br>VS Code で画像を開く"]
```

**やること**：準備（1章）→ 仕組みを見る（2章）→ 学習を1回流す（3章）→ 課題をまとめる（4章）。5章は余裕のある人向けです。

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

行の先頭が `/work$` のような表示に変わればコンテナの中です。`exit` で出られます。以降、行の右に「コンテナ内」「コンテナの外」と書いた方で実行してください。

```bash
python exercises/00_check_env.py   # コンテナ内
```

「環境は正常です。」と出て、`outputs/00_mnist.png` ができていれば準備完了です。

### 研究室サーバーを使う場合

まず上の手順で、全員が自分のパソコンに Docker の環境を作り、`00_check_env.py` まで動かしてください。そのうえでサーバーを使う人は、次に進みます。

接続先・ユーザー名・ポート番号は4年生に確認し、自分の公開鍵を登録してもらってください。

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
   loginctl enable-linger          # 接続を切っても Docker を止めない
   docker run --rm hello-world     # メッセージが出れば成功
   ```
4. サーバー上でも、上の手順と同じように `git clone` から進める。`code .` の代わりに、VS Code の「フォルダーを開く」で clone したフォルダを開く。

## 2. 仕組みを見る（コンテナ内）

```bash
python exercises/01_conv_by_hand.py     # 畳み込み・プーリングの順伝播と逆伝播
python exercises/02_forward_shapes.py   # 各層でデータの形がどう変わるか

cd deep-learning-from-scratch/ch07
python gradient_check.py                # 逆伝播が数値微分とほぼ一致するか
cd /work
```

どれも数秒で終わります。CNN 本体は `deep-learning-from-scratch/ch07/simple_convnet.py`、各層の中身は `deep-learning-from-scratch/common/layers.py` です。公式コードは、その章のフォルダに移動してから実行します。

## 3. 学習を1回流す（コンテナの外）

公式の `train_convnet.py` を、そのままの設定（訓練データ6万枚、20エポック）で1回流します。時間がかかるので、裏側で動かします。`exit` でコンテナから出て、実行してください。

```bash
docker compose run -d --name zero1-train cnn bash -c "cd deep-learning-from-scratch/ch07 && python train_convnet.py"
```

| やりたいこと | コマンド（コンテナの外） |
|---|---|
| 進み具合を見る（`Ctrl+C` で表示だけ終わる） | `docker logs -f --tail 5 zero1-train` |
| エポックごとの精度だけを見る | `docker logs zero1-train \| grep epoch` |
| 途中でやめる | `docker stop zero1-train` |
| 終わったあと・やり直す前の片付け | `docker rm zero1-train` |

所要時間は、Apple シリコンの Mac で約17分でした。研究室サーバーでは、1人で約25分、6人同時で約1時間11分でした（他の利用者がいない状態での実測）。PC によってはさらにかかります。重みは最後にまとめて保存されるので、途中で止めるとやり直しです。自分のパソコンでは、スリープさせないでください。

`Final Test Accuracy` と「図を保存」が出たら完了です。グラフは `outputs/train_convnet_1.png` です。続けて、自分が学習したフィルタを見ます。

```bash
docker compose run --rm cnn bash        # コンテナの外 → コンテナに入る
cd deep-learning-from-scratch/ch07      # ここからコンテナ内
python visualize_filter.py              # 学習前(_1)と学習後(_2)のフィルタ
python apply_filter.py                  # 画像にフィルタをかけた結果
cd /work
```

## 4. 課題

「**結果 → なぜそうなったか**」を自分の言葉で説明してください。

1. **順伝播・逆伝播**　`01` の出力と勾配を1か所ずつ紙で計算し、どう求めたか説明する。
2. **データの形**　`02` の各層で、形とパラメータ数がなぜそうなるか説明する。
3. **学習**　`train_convnet_1.png` から、精度がどう変わったか、過学習しているかを説明する。
4. **フィルタ**　学習前後のフィルタと、`apply_filter_2.png` を見て、畳み込み層が何をしているか説明する。

## 5. 余裕のある人向け（コンテナ内）

| コマンド | 試すこと |
|---|---|
| `python exercises/03_train.py` | 5,000枚×5エポックの短い学習。下の条件と比べる |
| `python exercises/03_train.py --lr 0.1` | 学習率を変える（`0.01`、`0.00001` も） |
| `python exercises/03_train.py --filters 5` | フィルタの枚数を変える（`--filter-size 7` も） |
| `python exercises/03_train.py --train-size 500 --epochs 50` | 同じ更新回数でデータを減らす（過学習） |
| `python exercises/04_mlp_vs_cnn.py` | 全結合ネット（MLP、4・5章で学んだもの）と CNN を比べる。`--epochs 5` でも試す |
| `python exercises/05_my_digit.py my_digits/画像名` | 自分の手書き数字を予測する。先に `03` を実行し、PNG か JPEG を `my_digits/` に入れる |
| `cd deep-learning-from-scratch/ch08 && python misclassified_mnist.py` | 深い CNN が間違えた画像を見る。終わったら `cd /work` |

`03` は約25秒、`04` は約1分10秒です（Apple シリコンの Mac での実測）。PC によっては数倍かかります。

## 6. 困ったとき

| 症状 | 対処 |
|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop を起動する。Windows は WSL Integration も確認 |
| 「公式コードが見つかりません」 | コンテナの外で `git submodule update --init` |
| `Permission denied`（Linux / WSL） | `./setup.sh` を実行し、コンテナに入り直す |
| 図が表示されない | 画面には出ません。`outputs/` の PNG を VS Code で開く |
| `No module named 'common'` など | 公式コードは、その章のフォルダに `cd` してから実行する |
| `params.pkl` を配布時の状態に戻したい | コンテナの外で `git -C deep-learning-from-scratch checkout -- ch07/params.pkl` |
| `zero1-train` is already in use と出る | コンテナの外で `docker rm zero1-train`（実行中のものは消えません） |
| 学習がとても遅い | 他の重い処理を止める。間に合わなければ、`python exercises/03_train.py --train-size 30000`（約2分）の結果で課題3を説明してもよい |

解決しなければ、実行したコマンドとエラー全文を控えてゼミで相談してください。

## 出典とライセンス

- `deep-learning-from-scratch/` は、[公式リポジトリ](https://github.com/oreilly-japan/deep-learning-from-scratch)への参照（submodule）です。公式コードは MIT License、Copyright (c) 2016 Koki Saitoh です。
- それ以外のファイルは、このリポジトリの [LICENSE](LICENSE)（MIT License）に従います。
- MNIST は実行時に各自の環境へダウンロードされ、このリポジトリには含まれません。
- 本教材は書籍の著者・出版社とは関係のない、学習用の非公式教材です。
