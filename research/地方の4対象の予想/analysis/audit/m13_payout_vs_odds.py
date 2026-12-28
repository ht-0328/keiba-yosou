"""払戻と確定オッズが合わないレースを、対象ごと・日ごとに数え、元ファイルのいちばん新しい断面（0B41 の確定）とも比べる。門を開けた対象だけを見る。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m13_payout_vs_odds.py" ばんえい 高知ファイナル 交流重賞
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import base  # noqa: E402
import numpy as np  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import raw_odds  # noqa: E402

TICKETS = ("単勝", "馬連", "馬単", "3連複", "3連単")
KEYS = ["race_id", "ticket", "a", "b", "c"]
SINCE = "2026-11-01"


def pairs(ids: set[str]) -> pd.DataFrame:
    """当たりの組ごとの、払戻（÷100）と確定オッズ。同着（1つの券種に当たりが2つ）のレースは除く。"""
    paid = pd.read_parquet(base.DATA / "payouts.parquet", filters=[("race_id", "in", list(ids))])
    paid = paid[paid["ticket"].isin(TICKETS) & (paid["a"] > 0)]
    paid = paid[paid.groupby(["race_id", "ticket"])["payout"].transform("size") == 1]
    odds = pd.concat([pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(ids))]).assign(ticket=ticket) for ticket in TICKETS])
    paid, odds = [table.astype({"a": int, "b": int, "c": int}) for table in (paid, odds.fillna({"b": 0, "c": 0}))]
    return paid.merge(odds, on=KEYS).assign(rate=lambda t: t["payout"] / 100 / t["odds"], day=lambda t: t["race_id"].str[:8])


def shown(ids: set[str]) -> pd.DataFrame:
    """元ファイルの、確定の断面の単勝オッズ。"""
    raw = pd.read_parquet(base.DATA / "raw-0B41-最後.parquet")
    raw = raw[raw["race_id"].isin(ids) & (raw["which"] == "final")].reset_index(drop=True)
    win = raw_odds.parse_o1(raw["raw"])["win"]
    row, column = np.nonzero(np.isfinite(win))
    return pd.DataFrame({"race_id": raw["race_id"].to_numpy()[row], "a": column + 1, "file": win[row, column], "minutes_before": raw["minutes_before"].to_numpy()[row]})


def main() -> None:
    races = pd.read_parquet(base.DATA / "races.parquet")
    for target in sys.argv[1:]:
        opened.confirm(target)
        ids = set(races.loc[(races["target"] == target) & (races["date"] >= "2024-01-01"), "race_id"])
        table = pairs(ids).assign(off=lambda t: (t["rate"] - 1).abs() > 0.02)
        table["month"] = table["day"].str[:6]
        by = table.groupby("month").agg(組=("off", "size"), ずれ=("off", "sum"), 払戻が高い=("rate", lambda some: int((some > 1.02).sum())), 払戻が低い=("rate", lambda some: int((some < 0.98).sum())), 平均の比=("rate", "mean"))
        print(target, "\n", by[by["ずれ"] > 0].round(3).to_string())
        late = table[(table["day"] >= SINCE.replace("-", "")) & table["off"]]
        print("ずれの始まり", late["day"].min(), "ずれた分の比", late["rate"].describe().round(3).to_dict() if len(late) else "")
        single = table[(table["ticket"] == "単勝") & (table["day"] >= "20261123")].merge(shown(ids), on=["race_id", "a"], how="left")
        if len(single):
            print("11-23 から 単勝", len(single), "払戻＝確定オッズの表", int((~single["off"]).sum()), "払戻＝元ファイルの確定", int(((single["payout"] / 100 / single["file"] - 1).abs() < 0.02).sum()), "表＝元ファイル", int(((single["odds"] / single["file"] - 1).abs() < 0.02).sum()))
            print(single[["race_id", "a", "payout", "odds", "file", "minutes_before"]].head(24).to_string())


if __name__ == "__main__":
    main()
