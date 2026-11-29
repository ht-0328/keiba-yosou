"""発走前の通知（--local）の朝の準備で、その日の事実表の写し（前の日までの事実表）を作っておく。

    uv run python tools/発走前の通知/warm_facts.py --local --day 2026-11-30 --facts-cache reports/発走前の通知/事実表の写し

写しがあれば、レースごとの予想（local_predict.py --facts-cache）は事実表を全部作らずに済む（地方で 70 秒ほど → 4 秒ほど）。
写しが今の元DB で使えるものなら何もしない。中央は朝の全レースの予想（forecast.py --facts-cache）が同じ写しを作るので、これは使わない。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0])]

from 共通 import cli, db  # noqa: E402
from 共通.facts_cache import FactsCache  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--day", required=True, help="開催日 YYYY-MM-DD（この日より前の行を写しにする）")
    parser.add_argument("--facts-cache", type=Path, required=True, help="事実表の写しの置き場所")
    parser.add_argument("--local", action="store_true", help="地方の元DB（nvdata-store）。省略すると中央の元DB（jvdata-store）")
    parser.add_argument("--db", default=None, help="元DB のパス（省略すると --local かどうかで既定の元DB）")
    return parser


def main(args: argparse.Namespace) -> None:
    default = db.LOCAL if args.local else db.JRA
    with db.open_db(args.db, default=default) as con:
        print(FactsCache(args.facts_cache).prepare(con, db.resolve_db(args.db, default), args.day), file=sys.stderr, flush=True)


if __name__ == "__main__":
    cli.run(build_parser(), main)
