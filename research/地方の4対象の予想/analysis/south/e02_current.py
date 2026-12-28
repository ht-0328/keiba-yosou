"""今の本番の方式（tools/地方の直前の買い目 の「荒れるレースで勝負」）を、南関東の作る・選ぶの期間で、この研究と同じ精算で数える。

再現は前の研究の a02（保存済みの表・発走 12 分前）を使う。「データ不足」は、その保存済みの表に無いレース（オッズの断面はあるものがほとんど）。注意: 今の線（頭数 11・支持 70%・買う馬らしさ 0.55・戻り 1.0）は、この期間の成績を見て選ばれているので、成績は高めに出ている。
"""

from __future__ import annotations

import sys

import pandas as pd
import setup

import base
import common
import money
import report


def main() -> None:
    common.lower_priority()
    import a02_current_diag as current          # この中で「lab」という名前の前の部品を読む

    horses, _, _ = current.load()
    book = money.Book.read()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[races["target"] == setup.TARGET]
    horses = horses[horses["race_id"].isin(set(races["race_id"]))]
    chosen = current.picks(horses, current.Rule())
    battle = chosen[chosen["battle"]]
    results = []
    for name, (first, end) in setup.PERIODS.items():
        part = races[(races["date"] >= first) & (races["date"] < end)]
        inside = battle[battle.index.isin(set(part["race_id"]))]
        ids = set(part["race_id"])
        lost = ids - set(chosen.index)
        bets = current.tickets(inside).rename(columns={"pop": "rank"})
        results.append(report.evaluate(f"今の方式・{name}", part, bets, book, lost))
        print(report.line(results[-1]))
        single = bets[bets["ticket"] == "単勝"]
        if len(single):
            print("   単勝だけ:", report.line(report.evaluate("単勝", part, single, book, lost)))
    # 参考: 全レースの ◎（買う馬らしさ1位）と1番人気の単勝
    head = chosen.reset_index()[["race_id", "head"]].rename(columns={"head": "a"}).assign(ticket="単勝", b=0, c=0, stake=100.0)
    favorite = horses[horses["pop12"] == 1][["race_id", "horse_no"]].rename(columns={"horse_no": "a"}).assign(ticket="単勝", b=0, c=0, stake=100.0)
    for title, table in (("今の ◎ の単勝（全レース）", head), ("1番人気の単勝（全レース）", favorite)):
        for name, (first, end) in setup.PERIODS.items():
            part = races[(races["date"] >= first) & (races["date"] < end)]
            print(report.line(report.evaluate(f"{title}・{name}", part, table[table["race_id"].isin(set(part["race_id"]))], book)))
    (setup.OUT / "01-今の方式の成績.md").write_text("# 今の方式の成績（南関東・発走12分前）\n\n" + report.markdown(results) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
