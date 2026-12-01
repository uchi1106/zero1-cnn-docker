"""plt.show() を PNG 保存に置き換える Matplotlib のバックエンド。

コンテナには画面がないため、公式コードの plt.show() では図を表示できない。
このファイルを MPLBACKEND に指定すると、公式コードを書き換えずに、
図が outputs/<スクリプト名>_<番号>.png として保存される。
"""
import sys
from pathlib import Path

from matplotlib.backend_bases import FigureManagerBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib._pylab_helpers import Gcf

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
_count = 0


class FigureManager(FigureManagerBase):
    @classmethod
    def pyplot_show(cls, *, block=None):
        global _count
        OUTPUT_DIR.mkdir(exist_ok=True)
        stem = Path(sys.argv[0]).stem or "figure"
        for manager in Gcf.get_all_fig_managers():
            _count += 1
            path = OUTPUT_DIR / f"{stem}_{_count}.png"
            manager.canvas.figure.savefig(path, dpi=150)
            print(f"図を保存: outputs/{path.name}")
        Gcf.destroy_all()


class FigureCanvas(FigureCanvasAgg):
    manager_class = FigureManager
