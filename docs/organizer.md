# 4年生向けメモ

**配布前に「サーバーで6人同時の全データ学習が1時間半以内に終わるか」を確認してください。** 超える場合は、エポック数か実施方法を変えます。

## 3年生にやってもらうこと

| 段階 | 内容 | README |
|---|---|---|
| 必須 | 自分のパソコンでの Docker 環境構築（サーバーを使う人も）、仕組みの確認、公式 `train_convnet.py` を1回（6万枚×20エポック）、課題1〜4 | 1〜4章 |
| 任意 | 条件を変える実験、全結合ネットとの比較、手書き数字 | 5章 |

## 配布前の準備

- [ ] 3年生のサーバーアカウント作成と公開鍵登録（鍵認証のみの場合）
- [ ] 自宅からサーバーへの接続可否の確認
- [ ] Windows + WSL の実機で、README を最初から1回通す
- [ ] 4年生2〜3人が別アカウントで、VS Code 接続から学習まで同時に通す
- [ ] 下のサーバー実験

3年生を `docker` グループに入れないでください（実質的に管理者権限を渡すことになります）。各自の rootless Docker を使います。

## サーバー実験

| 確認すること | 合格の目安 |
|---|---|
| 1人で `train_convnet.py` を完走 | 時間と最終精度を記録 |
| 6人同時に完走 | 全員 90分以内、エラーなし |
| メモリ | 1コンテナの最大が上限の 2GB 未満 |
| SSH をすべて切って接続し直す | 学習が続いている（`loginctl enable-linger` を実行した状態） |

6人同時の模擬（clone したフォルダを `test-1`〜`test-6` に複製して実行）：

```bash
for i in 1 2 3 4 5 6; do
  (cd ~/test-$i && docker compose run -d --name zero1-test-$i cnn \
    bash -c "cd deep-learning-from-scratch/ch07 && python train_convnet.py")
done
docker stats --no-stream                                  # 途中の CPU・メモリ
docker wait zero1-test-{1..6}                             # 全部 0 なら正常終了
for i in 1 2 3 4 5 6; do
  docker inspect zero1-test-$i --format '{{.State.StartedAt}} {{.State.FinishedAt}}'
done
docker rm zero1-test-{1..6}                               # 片付け
```

90分を超えたら、実施時間をずらすか、`train_convnet.py` の `max_epochs` を 10 にします（約半分の時間になる見込み）。

## 設計上の注意

- `OPENBLAS_NUM_THREADS=1` を外さない。8コアのサーバーで8スレッド×6人にすると、2エポックの短い学習でも約2分で終わらなかった
- `compose.yaml` に `cpus:` を書かない。rootless Docker の環境によっては起動エラーになる
- `setup.sh` を必ず実行してもらう。rootless Docker では、そのままだとファイルに書き込めない
- 公式コードは submodule。改造せず、コピーもしない（`lena` 画像は権利が別のため）
