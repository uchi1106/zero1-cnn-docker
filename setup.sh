#!/usr/bin/env bash
# コンテナをどのユーザーで動かすかを .env に記録する。最初に1回だけ実行する。
set -eu
cd "$(dirname "$0")"

if ! security=$(docker info --format '{{.SecurityOptions}}' 2>/dev/null); then
    echo "Docker に接続できません。README の「困ったとき」を確認してください。" >&2
    exit 1
fi

if [[ "$security" == *rootless* ]]; then
    # rootless Docker では、コンテナ内の 0 番（root）が「サーバー上の自分」に対応する
    uid=0 gid=0
else
    uid=$(id -u) gid=$(id -g)
fi
printf 'UID=%s\nGID=%s\n' "$uid" "$gid" > .env
echo "設定しました: UID=$uid GID=$gid"
