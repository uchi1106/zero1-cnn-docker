"""追加スクリプトの共通処理（公式コードの読み込みと図の保存）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "deep-learning-from-scratch"
OUTPUTS = ROOT / "outputs"

if not (BOOK / "ch07" / "simple_convnet.py").exists():
    sys.exit(
        "公式コードが見つかりません。\n"
        "コンテナの外（VS Code の別ターミナル）で、次を実行してください。\n"
        "  git submodule update --init"
    )

sys.path[:0] = [str(BOOK), str(BOOK / "ch07")]
OUTPUTS.mkdir(exist_ok=True)


def save_figure(fig, name):
    path = OUTPUTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"図を保存: outputs/{name}")


def count_params(network):
    return sum(p.size for p in network.params.values())
