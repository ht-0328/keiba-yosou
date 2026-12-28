"""下調べ: 交流重賞の「荒れやすい」レースで、4番人気以下の単勝・複勝を買うといくら戻るか（買う時刻は 14 分前）。

荒れやすさの確かめで、このレースの4番人気以下が見込みより多く勝っていたため。出力は notice/荒れる交流重賞の下調べ.md。
"""

from __future__ import annotations

import pandas as pd

import n01_roughness_lines as lines
from n01_roughness_lines import base, common, odds, roughness

import json

import money


def main() -> None:
    limits = tuple(json.loads((base.DATA / "notice-roughness.json").read_text(encoding="utf-8"))[base.GRADED])
    book, rows = money.Book.read(), []
    for period in ("作る", "選ぶ"):
        horses = odds.live(base.GRADED, period, base.MAIN_MINUTES)[0]
        horses["rank"] = horses.groupby("race_id")["win"].rank(method="first").astype(int)
        horses["name"] = horses["race_id"].map({row.race_id: roughness.judge(row.chance, limits).name for row in lines.chances(base.GRADED, period).itertuples()})
        for name in roughness.NAMES:
            for title, low, high in (("1", 1, 1), ("2〜3", 2, 3), ("4〜5", 4, 5), ("6〜8", 6, 8), ("4〜8", 4, 8), ("9〜", 9, 99)):
                part = horses[(horses["name"] == name) & horses["rank"].between(low, high)]
                cells = []
                for ticket in ("単勝", "複勝"):
                    bets = pd.DataFrame({"race_id": part["race_id"], "ticket": ticket, "a": part["horse_no"], "b": 0, "c": 0, "stake": 100})
                    done = money.settle(bets, book)
                    kept = done[~done["refunded"]]
                    top = kept["paid"].sort_values(ascending=False)
                    cells += [common.pct((kept["paid"] > 0).mean()), common.pct(kept["paid"].sum() / kept["stake"].sum()), common.pct(top.iloc[3:].sum() / kept["stake"].sum())]
                rows.append([period, name, title, part["race_id"].nunique(), len(part), *cells])
    body = common.table(["期間", "荒れやすさ", "人気", "レース", "点", "単勝の的中", "単勝の回収率", "上位3件除き", "複勝の的中", "複勝の回収率", "上位3件除き"], rows)
    (lines.OUT / "荒れる交流重賞の下調べ.md").write_text(f"# 荒れる交流重賞の下調べ\n\n{body}\n", encoding="utf-8", newline="\n")
    print(body)


if __name__ == "__main__":
    main()
