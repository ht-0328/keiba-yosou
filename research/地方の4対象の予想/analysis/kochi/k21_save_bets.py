"""決めた方式（推奨度ごとの予算）の買い目を、4対象の合算のために決まった形で保存する（作る・選ぶ。14分前と12分前）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k21_save_bets.py"

出力は reports/地方の4対象の予想/data/bets-高知ファイナル-<期間>-K<K>.parquet と missing-高知ファイナル-<期間>-K<K>.json。
「最後」の分は evaluate_final.py が保存する。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import backtest  # noqa: E402
import k18_results  # noqa: E402
import report  # noqa: E402


def main() -> None:
    for k, table in k18_results.boards((14, 12)).items():
        if k == 0:
            continue
        bets = backtest.bet_table(table, backtest.decided(table))
        for period, dates in (("作る", here.is_make), ("選ぶ", here.is_choose)):
            backtest.save_for_total(table, bets, period, dates)
            print(report.line(backtest.within(table, bets, f"{period}・{k}分前", dates)))


if __name__ == "__main__":
    main()
