# 土台にするイメージ。Python 3.12 だけが入った軽量な Linux (Debian)
FROM python:3.12-slim

# 以降の命令を実行する場所。コンテナに入ったときの最初の場所にもなる
WORKDIR /work

# ライブラリの一覧だけを先にコピーする。
# 一覧が変わらない限り、次の pip install は前回の結果（キャッシュ）が使われて速い
COPY requirements.txt /tmp/requirements.txt

# NumPy と Matplotlib をインストールする
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# 実験コードはここではコピーしない。
# compose.yaml の volumes で、手元のフォルダをコンテナから直接見えるようにする

# コンテナを起動したときに実行するコマンド
CMD ["bash"]
