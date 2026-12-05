"""比べる対象のレースを決めて、一覧をファイルに書く。

    uv run python research/発走前と確定のオッズの食い違い/analysis/targets.py --db <手を入れる前の元DB の写し>

対象は、発走前の通知が発走の直前に予想したレース（``reports/今週の予想/`` の記録）のうち、確定のオッズが全部の券種にあるもの。
レースごとに、通知が見た単勝オッズの断面（記録の単勝オッズと同じ値の断面）も探して書く。DB は読むだけ。
書く先は ``reports/発走前と確定のオッズの食い違い/対象のレース.json``。そろえる・予想し直す・比べるのどれも、この一覧を読む。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from 発走前と確定のオッズの食い違い.analysis.notified_races import NotifiedRaces  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.target_finder import TargetFinder  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.target_races import TargetRaces  # noqa: E402


def main(args: argparse.Namespace) -> None:
    notified = NotifiedRaces(args.forecasts) if args.forecasts else NotifiedRaces()
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        races = TargetFinder(con, notified).find()
    finally:
        con.close()
    path = TargetRaces().save(races)
    seen = sum(1 for race in races if race.seen)
    print(f"通知のレース {len(notified.read())} のうち、対象 {len(races)} レース・{len({race.day for race in races})} 日"
          f"（通知が見た単勝オッズの断面が分かったレース {seen}）: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, required=True, help="手を入れる前の元DB の写し（読むだけ）")
    parser.add_argument("--forecasts", type=Path, default=None, help="通知の記録の置き場所（既定: reports/今週の予想）")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
