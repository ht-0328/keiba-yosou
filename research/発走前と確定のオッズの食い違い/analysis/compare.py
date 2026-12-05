"""通知が予想したレースを、オッズの状態ごとに予想し直した結果を比べて、文書にする。

    uv run python research/発走前と確定のオッズの食い違い/analysis/compare.py
    uv run python research/発走前と確定のオッズの食い違い/analysis/compare.py --db <元DB の写し>

先に ``targets.py``・``prepare_copy.py``・``rerun.py`` で、状態ごとの予想（``reports/発走前と確定のオッズの食い違い/予想/<状態の名前>/``）を作っておく。
比べるのは、対象のレース（``対象のレース.json``）のうち、どの状態の予想もそろったレースだけ。着順と払戻は元DB（``--db`` で写し）から読む。読むだけ。
書く先は Git の対象外の ``reports/発走前と確定のオッズの食い違い/比べ.md``（標準出力にも出す）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "src"), str(PROJECT / "research")]

from 発走前と確定のオッズの食い違い.analysis.comparison_report import ComparisonReport  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.folders import FORECASTS, REPORT  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.notified_races import NotifiedRaces  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.period_outcome import PeriodOutcome  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.state_forecasts import StateForecasts  # noqa: E402
from 発走前と確定のオッズの食い違い.analysis.target_races import TargetRaces  # noqa: E402


def main(args: argparse.Namespace) -> None:
    forecasts = StateForecasts.read(NotifiedRaces(), args.forecasts, TargetRaces().load())
    outcome = PeriodOutcome.read({race.day for race in forecasts.races}, args.db)
    text = ComparisonReport(outcome).markdown(forecasts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=None, help="着順と払戻を読む DuckDB（既定は元DB。読むだけ）")
    parser.add_argument("--forecasts", type=Path, default=FORECASTS, help="状態ごとの予想の置き場所")
    parser.add_argument("--out", type=Path, default=REPORT, help="文書を書く先")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
