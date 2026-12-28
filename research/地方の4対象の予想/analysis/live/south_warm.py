"""南関東の、その日のレースに使うモデルと係数を、発走前の判断より先に作っておく。朝の準備（並行記録と同じ段を本番の置き場で流したあと）に流す。

    south_warm.py 2026-12-29          # その日（開催日）

作るもの: その月のオッズの動きのモデル・値付けの係数（south_models.warm）と、前の日までの事実表の写し（south_materials.past_file）。
どれも、置いてなければ発走前の判断が自分で作る（最初のレースだけ 10〜15 秒ほど遅くなる）ので、これは速さのためだけにある。
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import live_places  # noqa: E402


def main() -> int:
    day = sys.argv[1]
    live_places.enter(live_places.next_day(day))

    import base
    import places

    live_places.must_be_live()
    places.open_copy(base.SOUTH)

    import south_materials
    import south_models

    for name, value in south_models.warm(day).items():
        print(f"{name}: {value}", flush=True)
    print(f"前の日までの事実表: {south_materials.past_file(day).name}", flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
