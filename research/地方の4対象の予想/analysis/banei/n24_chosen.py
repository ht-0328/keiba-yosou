"""決めた形（strategy.PLAN）の成績を「作る」「選ぶ」で数え、合算用の買い目の表と、報告の表を作る。 n24_chosen.py [分前 …]（省けば 14 と 12）

オッズが古いか無いレースは、オッズを使わない形で印だけを付けて見送る。
出力: data/bets-ばんえい-<期間>-K<分>.parquet ほか（saved.py）・banei/10-決めた形-K<分>.md
"""

from __future__ import annotations

import sys

import pandas as pd

import runs
import backtest
import common
import money
import pipeline
import saved
import strategy
from evaluate_final import FORM, SEEDS


def tables(minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2回目からは、作り置きの表（n19_tables.py）を読む。"""
    tail = "" if minutes == 14 else f"-K{minutes}"
    horses, table = runs.DATA / f"main-mix{tail}-horses.parquet", runs.DATA / f"cand-main-mix{tail}.parquet"
    return (pd.read_parquet(horses), pd.read_parquet(table)) if horses.exists() and table.exists() else pipeline.tables("作る＋選ぶ", minutes, SEEDS)[FORM]


def section(period: str, minutes: int, main: tuple[pd.DataFrame, pd.DataFrame], backup: tuple[pd.DataFrame, pd.DataFrame], book: money.Book) -> list[str]:
    made, missing = backtest.decisions(period, *main, book, backup=backup)
    whole = pd.concat([main[1], backup[1][~backup[1]["race_id"].isin(set(main[1]["race_id"]))]], ignore_index=True)
    horses = pd.concat([main[0], backup[0][~backup[0]["race_id"].isin(set(main[0]["race_id"]))]], ignore_index=True)
    bets = saved.save(period, minutes, made, missing, horses, whole)
    result = backtest.evaluate(f"決めた形・{period}", period, made, missing, book, whole, horses)
    print(minutes, backtest.report.line(result), flush=True)
    blind = {one.race_id for one in made if one.race_id not in set(main[0]["race_id"])}
    expected = bets.merge(whole[["race_id", "ticket", "a", "b", "c", "p", "ev"]], on=["race_id", "ticket", "a", "b", "c"])
    check = expected.groupby("ticket").agg(点数=("p", "size"), 当たる見込み=("p", "mean"), 期待値の平均=("ev", "mean"))
    done = result.settled[result.settled["stake"] > 0]
    check = check.join(done.assign(hit=done["paid"] > 0).groupby("ticket").agg(実際の的中率=("hit", "mean"), 実際の回収率=("paid", lambda paid: float(paid.sum() / (100 * len(paid))))))
    return [f"# {period}（発走 {minutes} 分前）", "", backtest.report.line(result), "", f"オッズが古いか無くて、印だけのレース: {len(blind)}", "",
            backtest.report.markdown([result]), "", "## 見込みと実際", "", check.round(3).to_markdown(), "", "## 見送りの理由", "", *[f"- {reason}: {count}" for reason, count in backtest.skip_reasons(made).most_common()], *[f"- 予想できない（{reason}）: {list(missing.values()).count(reason)}" for reason in sorted(set(missing.values()))], "",
            "## 印ごとの成績", "", backtest.mark_table(period, made, horses, book).round(3).to_markdown(), "", "## 推奨度ごとの成績", "", backtest.by_confidence(result).round(3).to_markdown(), ""]


def main() -> None:
    common.lower_priority()
    book, backup = money.Book.read(), pipeline.blind_backup("作る＋選ぶ", SEEDS)
    for minutes in [int(name) for name in sys.argv[1:]] or [14, 12]:
        main_tables = tables(minutes)
        lines = [line for period in ("作る", "選ぶ") for line in section(period, minutes, main_tables, backup, book)]
        (runs.FOLDER / f"10-決めた形-K{minutes}.md").write_text("\n".join([str(strategy.PLAN), "", *lines]), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
