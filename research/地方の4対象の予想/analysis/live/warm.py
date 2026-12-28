"""朝の準備の段: その日のレースの判断に要るモデルを、先に用意する。 warm.py <対象> <開催日>

発走前の判断（decide.py）は、保存してあるモデルを読むだけにしたい。月・四半期・年の初めの日は、その区切りのモデルがまだ無いので、
対象ごとの本番の部品（live_<対象>.py）の ``warm(開催日)``（か ``prepare(開催日)``）が、ここで学んで残す（どちらも無い対象は、何もしない）。
対象ごとに別のプロセスで流す（対象のフォルダには同じ名前の部品があるので、1つのプロセスで2つの対象を読み込まない）。
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_places  # noqa: E402


def main() -> None:
    target, day = sys.argv[1], sys.argv[2]
    live_places.must_be_live()
    import places

    places.open_copy(target)
    module = importlib.import_module(live_places.MODULES[target])
    warm = getattr(module, "warm", None) or getattr(module, "prepare", None)
    if warm is None:
        print(f"{target}: 先に用意するモデルは無い", flush=True)
        return
    started = time.perf_counter()
    warm(day)
    print(f"{target}: その日のモデルを用意した（{time.perf_counter() - started:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
