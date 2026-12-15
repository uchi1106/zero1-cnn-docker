# Docker で動かす CNN 実験

Docker の中で『ゼロから作る Deep Learning』7章の CNN を動かすための教材です。環境を作り、学習のコードを1回最後まで動かせれば完了です。コードを書く必要はありません。

```mermaid
flowchart LR
  A["手元のフォルダ<br>VS Code で開く"] <-->|"同じファイルが見える"| B["コンテナ<br>Python + NumPy"]
  B -->|"図・学習結果を保存"| C["outputs/<br>VS Code で画像を開く"]
```

**やること**：準備（1章）→ 学習を1回流す（2章）。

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

## 2. 学習を1回流す（コンテナの外）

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

`Final Test Accuracy` と「図を保存」が出たら完了です。学習の様子のグラフは `outputs/train_convnet_1.png` です。

## 3. 困ったとき

| 症状 | 対処 |
|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop を起動する。Windows は WSL Integration も確認 |
| 「公式コードが見つかりません」 | コンテナの外で `git submodule update --init` |
| `Permission denied`（Linux / WSL） | `./setup.sh` を実行し、コンテナに入り直す |
| 図が表示されない | 画面には出ません。`outputs/` の PNG を VS Code で開く |
| `No module named 'common'` など | 公式コードは、その章のフォルダに `cd` してから実行する |
| `params.pkl` を配布時の状態に戻したい | コンテナの外で `git -C deep-learning-from-scratch checkout -- ch07/params.pkl` |
| `zero1-train` is already in use と出る | コンテナの外で `docker rm zero1-train`（実行中のものは消えません） |
| 学習がとても遅い | 他の重い処理を止める。それでも間に合わなければゼミで相談する |

解決しなければ、実行したコマンドとエラー全文を控えてゼミで相談してください。

## 出典とライセンス

- `deep-learning-from-scratch/` は、[公式リポジトリ](https://github.com/oreilly-japan/deep-learning-from-scratch)への参照（submodule）です。公式コードは MIT License、Copyright (c) 2016 Koki Saitoh です。
- それ以外のファイルは、このリポジトリの [LICENSE](LICENSE)（MIT License）に従います。
- MNIST は実行時に各自の環境へダウンロードされ、このリポジトリには含まれません。
- 本教材は書籍の著者・出版社とは関係のない、学習用の非公式教材です。
