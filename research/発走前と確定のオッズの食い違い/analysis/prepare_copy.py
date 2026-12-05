"""元DB の写しの中のオッズを、「通知のとき」か「確定」の状態にそろえる。

    uv run python research/発走前と確定のオッズの食い違い/analysis/prepare_copy.py --copy <写しの DuckDB> --state 通知のとき
    uv run python research/発走前と確定のオッズの食い違い/analysis/prepare_copy.py --copy <写しの DuckDB> --state 確定

対象は、先に ``targets.py`` で決めたレース（``reports/発走前と確定のオッズの食い違い/対象のレース.json``）。
写しは、元DB（``../jvdata-store/jvdata.duckdb``）を誰も書いていないとき（開催の無い時間）にファイルごと写して作る。
元DB そのものを渡すと止まる（元DB は読むだけ）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from 共通 import db  # noqa: E402

from 発走前と確定のオッズの食い違い.analysis.odds_state import OddsState  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.odds_state_editor import OddsStateEditor  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.target_races import TargetRaces  # noqa: E402


def main(args: argparse.Namespace) -> None:
    copy = args.copy.resolve()
    if copy == db.resolve_db(None, db.JRA).resolve():
        raise SystemExit("元DB は書き換えません。元DB の写しを --copy に渡してください")
    races = TargetRaces().load()
    state = OddsState.parse(args.state)
    con = duckdb.connect(str(copy))
    try:
        editor = OddsStateEditor(con)
        changed = editor.as_final(races) if state.uses_final_odds else editor.as_notified(races)
    finally:
        con.close()
    print(f"{len(races)} レースのオッズを「{state.label}」の状態にしました（変えた親の行 {changed:,}）: {copy}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copy", type=Path, required=True, help="元DB の写しの DuckDB（この中だけを書き換える）")
    parser.add_argument("--state", required=True, help="そろえる状態: 通知のとき・確定")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
