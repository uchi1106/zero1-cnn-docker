# Docker で動かす CNN 実験

『ゼロから作る Deep Learning』7章の CNN（畳み込みニューラルネットワーク）を、研究室サーバーの Docker の中で学習させ、結果を目で確かめる教材です。

## このリポジトリについて

**ねらい**：CNN を「読んだことがある」から「自分の手で学習させて、学習でモデルが変わる様子を見たことがある」にすること。あわせて、研究で毎日使う道具（SSH・Docker・VS Code）に慣れることです。

**やること**：上から順に読み、コマンドをそのまま実行すれば最後までできます。コードを書く必要はありません。

```mermaid
flowchart LR
  A["1. 読む<br>ゼロつく7章"] --> B["2. 環境を作る<br>SSH・Docker"]
  B --> C["3. 学習する<br>損失のグラフ"]
  C --> D["4. 結果を見る<br>判断の変化"]
```

| ファイル | 中身 |
|---|---|
| `exercises/00_check_env.py` | 環境の確認。MNIST を用意して画像を保存する |
| `exercises/01_train.py` | CNN を学習し、損失のグラフと、学習前・途中・最後の重みを保存する |
| `exercises/02_show_results.py` | 3 つの時点の重みで同じ画像を予測させ、判断の変化を図にする |
| `deep-learning-from-scratch/` | 書籍の公式コード（変更しない） |

## 1. まず読む

### 書籍

- 『ゼロから作る Deep Learning』（斎藤康毅、オライリー・ジャパン、2016）の **7章「畳み込みニューラルネットワーク」**。少なくとも 7.1〜7.5 を読んでください。このリポジトリで学習するモデルは、7.5 の `SimpleConvNet`（`deep-learning-from-scratch/ch07/simple_convnet.py`）そのものです。
  - 書籍のページ：[O'Reilly](https://www.oreilly.com/library/view/-/9784873117584/)
- 7章を読むときに、4・5章（ニューラルネットワークの学習、誤差逆伝播法）と 6章の Adam を見返せるようにしておくと楽です。

### 余裕があれば：CNN の論文

- **LeNet**：Y. LeCun ほか, "Gradient-Based Learning Applied to Document Recognition", Proceedings of the IEEE, 1998.（[PDF](https://www.cs.princeton.edu/courses/archive/spr08/cos598B/Lectures/LeCunEtAl.pdf)）
  手書き数字の認識に CNN を使った古典です。ゼロつくの `SimpleConvNet` は、この論文の LeNet-5 をさらに小さくした形です。図 2（LeNet-5 の構成）だけでも見る価値があります。
- **AlexNet**：A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", NeurIPS 2012.（[論文のページ](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)）
  大きな画像データ（ImageNet）で CNN が従来の手法に大差で勝ち、今の深層学習の流れを作った論文です。

### 読みやすい解説記事

- [CNNなんて怖くない！ その基本を見てみよう](https://atmarkit.itmedia.co.jp/ait/articles/2005/29/news029.html)（@IT、2020）：小さな図で、畳み込み・パディング・ストライドを説明しています。
- [AIの仕組みを理解する 第4回：画像認識の仕組みと畳み込みネットワーク](https://qiita.com/yuunaai17/items/1a312a384be52f3c7987)（Qiita、2026）：数式を使わずに、フィルタとプーリングの考え方を説明しています。
- [深層学習／ゼロから作るDeep Learning 第７章メモ](https://qiita.com/jun40vn/items/be48afbdd9da19f1e43e)（Qiita、2020）：7章のコード（`im2col`・Convolution・Pooling）を読むときの副読本に向いています。

## 2. 環境を作る

研究室サーバーに SSH でつなぎ、サーバーの上で Docker を使います。自分のパソコンに入れるのは VS Code だけです。

**4年生に聞いておくもの**：接続先（サーバーのアドレス）、ポート番号、ユーザー名。

### 2-1. SSH の鍵を作って、4年生に渡す（自分のパソコンで、最初の1回）

Mac はターミナル、Windows は PowerShell で実行します。

```bash
ssh-keygen -t ed25519
```

質問はすべて Enter で進めてかまいません。できた公開鍵（`~/.ssh/id_ed25519.pub`、Windows は `C:\Users\<名前>\.ssh\id_ed25519.pub`）の中身を4年生に送り、サーバーに登録してもらいます。**`.pub` の付いていない方（秘密鍵）は、誰にも渡さないでください。**

### 2-2. 接続先を書いて、VS Code でつなぐ

自分のパソコンの `~/.ssh/config`（Windows は `C:\Users\<名前>\.ssh\config`）に、次を書き足します。`<...>` は4年生に聞いた値に置き換えます。

```
Host zemi-server
    HostName <接続先>
    Port <ポート番号>
    User <ユーザー名>
    IdentityFile ~/.ssh/id_ed25519
```

VS Code に拡張機能「Remote - SSH」を入れ、左下の `><` のボタン →「Connect to Host」→ `zemi-server` を選びます。つながったら、メニューの「ターミナル → 新しいターミナル」を開きます。**ここから先のコマンドは、すべてこのターミナル（サーバーの上）で実行します。**

### 2-3. 自分専用の Docker を用意する（サーバーで、最初の1回）

```bash
dockerd-rootless-setuptool.sh install
systemctl --user enable --now docker
docker context use rootless
loginctl enable-linger          # 接続を切っても Docker を止めない
docker run --rm hello-world     # 「Hello from Docker!」と出れば成功
```

### 2-4. このリポジトリを取ってきて、環境を作る（サーバーで、最初の1回）

```bash
git clone --recurse-submodules https://github.com/uchi1106/zero1-cnn-docker.git
cd zero1-cnn-docker
./setup.sh                      # ファイルを書き込めるよう設定する
docker compose build            # イメージを作る（数分）
```

VS Code の「ファイル → フォルダーを開く」で、`zero1-cnn-docker` を開いておくと、あとで図をすぐ見られます。

### 2-5. 環境を確かめる

```bash
docker compose run --rm cnn python exercises/00_check_env.py
```

「環境は正常です。」と出て、`outputs/00_mnist.png` ができていれば準備完了です。VS Code の左のファイル一覧から開くと、手書き数字の画像が見られます。

<img src="docs/images/00_mnist.png" alt="MNIST の訓練画像10枚とそのラベル" width="480">

（この README の図は、研究室サーバーで手順どおりに実行して得たものです。乱数を固定しているので、自分の結果もほぼ同じになります。）

### 2-6. tmux の使い方を覚える

SSH の接続が切れると、そのターミナルで動いていた学習も止まってしまいます。そこで、**3章と4章のコマンドは tmux の中で実行します**。tmux の中で動かしたものは、接続が切れても、VS Code を閉じても、サーバーの上で動き続けます。

```bash
tmux -V                         # 「tmux 3.x」のように出れば使える（出なければ4年生に連絡）
tmux new -s cnn                 # 「cnn」という名前のセッションを作って入る
```

画面の下に緑の帯が出れば、tmux の中です。`tmux new` は、2-4 で `cd zero1-cnn-docker` したターミナル（または VS Code でこのフォルダを開いてから開いたターミナル）で実行してください。tmux の中は、作ったときのフォルダから始まるので、3章と4章のコマンドをそのまま実行できます。

| やりたいこと | 操作 |
|---|---|
| 動かしたまま tmux から抜ける | `Ctrl+b` を押して離し、続けて `d` |
| 抜けたセッションに戻る（接続し直したときも） | `tmux attach -t cnn` |
| セッションの一覧を見る | `tmux ls` |
| 使い終わったセッションを閉じる | tmux の中で `exit` |

`tmux new -s cnn` で「duplicate session」と出たら、もうセッションがあります。`tmux attach -t cnn` で戻ってください。

## 3. 学習する

`SimpleConvNet` を、MNIST の訓練データ6万枚で 5 エポック学習します。学習の途中で、**学習前・途中（100回更新したところ）・最後**の3つの時点の重みを保存します。

時間がかかるので、**tmux の中で**実行します。

```bash
tmux attach -t cnn              # tmux の外にいるときだけ。中にいればそのまま次へ
docker compose run --rm cnn python exercises/01_train.py
```

エポックごとに損失と精度が表示されます。待っている間は `Ctrl+b` → `d` で抜けてかまいません。SSH を切っても学習は続きます。様子を見るときは `tmux attach -t cnn` で戻ります。途中でやめるときは、tmux の中で `Ctrl+C` を押します。最後の重みは学習の終わりに保存されるので、途中でやめると最初からやり直しです。

所要時間の見込みは、サーバーを1人で使って 7分前後、6人同時で 20分前後です（同じサーバーで、公式の `train_convnet.py`（20エポック）が1人 25分・6人同時 71分だった実測から見積もった値）。

「学習が終わりました。」と出たら完了です。

**見るもの**：`outputs/01_loss.png`

- 左：更新ごとの損失（loss）。学習が進むと下がっていきます。点線が「途中」の重みを保存した所です。
- 右：エポックごとの精度（訓練とテスト、各1,000枚）。

ログの最後に、テストデータ1万枚全部での精度も出ます（手元で試したときは 0.9861）。

![損失は最初の数百回の更新で大きく下がり、精度は5エポックで 0.98 台まで上がる](docs/images/01_loss.png)

## 4. 結果を見る（推論）

保存した3つの時点の重みで、同じテスト画像を予測させます。これも tmux の中で実行します（数十秒で終わります）。

```bash
tmux attach -t cnn              # tmux の外にいるときだけ
docker compose run --rm cnn python exercises/02_show_results.py
```

**見るもの**：`outputs/02_predictions.png`

- 行が時点（上から学習前・途中・最後）、列がテスト画像です。
- 各画像の上に、モデルの予測（`pred`）と、その確からしさ（%）が出ます。緑は正解、赤は不正解です。下の `answer` が正解のラベルです。
- 学習前はでたらめに答え、途中で正解し始め、最後は自信を持って正解する、という変化が見えます。

![学習前はすべて不正解（確からしさ10%）、途中でほぼ正解、最後は全問正解](docs/images/02_predictions.png)

ターミナルにも、3つの時点のテストデータ全部での精度と、選んだ画像ごとの予測が出ます。画像を変えたいときは、`--seed 1` のように番号を変えて実行し直します。

```bash
docker compose run --rm cnn python exercises/02_show_results.py --seed 1
```

ここまでできれば完了です。tmux の中で `exit` を実行して、セッションを閉じておいてください。

## 困ったとき

| 症状 | 対処 |
|---|---|
| SSH でつながらない | `~/.ssh/config` の値と、公開鍵を登録してもらえたかを4年生に確認する |
| `no configuration file provided: not found` | `zero1-cnn-docker` のフォルダの外で実行しています。`cd` でこのフォルダに移ってから、もう一度実行する |
| `Cannot connect to the Docker daemon` | 2-3 のコマンドを、上から順にもう一度実行する |
| 「公式コードが見つかりません」 | `git submodule update --init` |
| `Permission denied` | `./setup.sh` を実行してから、もう一度実行する |
| 図が表示されない | 画面には出ません。`outputs/` の PNG を VS Code で開く |
| 「重みが見つかりません」 | 3章の学習を最後まで終えてから、4章を実行する |
| 接続し直したら学習の画面が見えない | `tmux attach -t cnn` で戻る。`tmux ls` で何も出なければ、tmux の外で動かしていた可能性があるので、2-6 からやり直す |
| 学習がとても遅い | 他の人が使っている可能性があります。そのまま待つか、ゼミで相談する |

解決しなければ、実行したコマンドとエラー全文を控えてゼミで相談してください。

## 出典とライセンス

- `deep-learning-from-scratch/` は、[公式リポジトリ](https://github.com/oreilly-japan/deep-learning-from-scratch)への参照（submodule）です。公式コードは MIT License、Copyright (c) 2016 Koki Saitoh です。
- それ以外のファイルは、このリポジトリの [LICENSE](LICENSE)（MIT License）に従います。
- MNIST は実行時に各自の環境へダウンロードされ、このリポジトリには含まれません。
- 本教材は書籍の著者・出版社とは関係のない、学習用の非公式教材です。
