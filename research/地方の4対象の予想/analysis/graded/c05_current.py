"""今の方式（地方の共通モデル）を交流重賞にそのまま当てたときの成績を、この研究の物差し（report）で出す。

    python c05_current.py

- 今の方式の判断は、前の研究の a02_current_diag（締め切り 12 分前のオッズの保存済みの表。前の期間だけで学んだ値）をそのまま使う。値があるのは 2024-07 以降なので、「選ぶ」の期間だけ。
- 「今の方式」= 勝負の線を満たしたレースだけ買う（本番と同じ）。「線を外して全レース」= 同じ印と買い目を、全レースで出した場合。
出力は graded/02-今の方式.md。
"""

from __future__ import annotations

import pandas as pd

import g_common as g
from g_common import base, common

import a02_current_diag as current
import money
import odds
import report


def main() -> None:
    common.lower_priority()
    horses, _, _ = current.load()
    races = odds.races(base.GRADED, "選ぶ")
    horses = horses[horses["race_id"].isin(races["race_id"])]
    print("今の方式の表にある交流重賞", horses["race_id"].nunique(), "/", len(races), horses["race_date"].min(), horses["race_date"].max())
    chosen = current.picks(horses, current.Rule())
    book = money.Book.read()
    missing = set(races["race_id"]) - set(chosen.index)
    results = []
    for title, part in (("今の方式", chosen[chosen["battle"]]), ("線を外して全レース", chosen)):
        bets = current.tickets(part).rename(columns={"pop": "rank"})
        results.append(report.evaluate(title, races, bets, book, missing))
        print(report.line(results[-1]))
    head = chosen.reset_index()
    marks = [["◎（今の方式の軸）", len(head), common.pct(head["won"].mean()), common.pct(head["top3"].mean()), f"{head['pop12'].mean():.1f}", f"{head['odds12'].mean():.1f}"]]
    g.write(g.OUT / "02-今の方式.md", ["# 今の方式（地方の共通モデル）を交流重賞に当てたときの成績（選ぶの期間）", "",
                                 f"- 今の方式の値があるのは {len(chosen)} レース / {len(races)} レース。残りは保存済みの表に無い（中止と写しの欠けを含む）。「作る」の期間は、前の期間だけで学んだ値が無いので出せない。", "",
                                 common.table(["印", "頭数", "勝率", "3着以内率", "平均人気", "平均オッズ"], marks), "", report.markdown(results)])


if __name__ == "__main__":
    main()
