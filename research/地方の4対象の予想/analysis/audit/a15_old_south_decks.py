"""南関東の「買う時刻の表」を、いろいろな時刻と、5分おきに届く版で作って、自分の置き場に保存する。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/a15_old_south_decks.py"

- 元は、前の研究が集めた時系列オッズの断片（south/decks.py と同じ）。元DB は開かない。
- 14 分前と 12 分前の表が、研究で保存した表と同じ（1つの値も違わない）ことを確かめる。
出力は audit/古いオッズ/data/南関東/<届き方>/deck-K<分>[-最後].parquet と 南関東の表.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import old_south  # noqa: E402
import ahead  # noqa: E402
import base  # noqa: E402
import old_odds  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import write_guard  # noqa: E402

WANTED = {old_odds.ALL: (30, 22, 20, 18, 17, 15, 14, 12, 10, 8, 5, 3, 2, 1), old_odds.FIVE: (17,), old_odds.FIVE_REAL: (17, 16)}
SAVED = (14, 12)


def main() -> None:
    write_guard.install(old_odds.OUT)
    opened.confirm(base.SOUTH)
    parts = []
    for last in ("", ahead.LAST):
        parts.append(old_south.make(WANTED, last))
        for offset in SAVED:
            print("研究の表との比べ:", old_south.same_deck(offset, last), flush=True)
    pd.concat(parts, ignore_index=True).to_csv(old_odds.DATA / "南関東の表.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
