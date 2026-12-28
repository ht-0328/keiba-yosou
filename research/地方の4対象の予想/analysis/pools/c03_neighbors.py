"""隣どうしの馬番・同じ枠の2頭が、そろって来やすいかを数える（対象ごと）。

    uv run python "research/地方の4対象の予想/analysis/pools/c03_neighbors.py"

着順の部品（pool_order）は「馬どうしは無関係」と置く。その確率と、馬番の差ごとの実際の当たりを比べ、確定オッズで全部買った回収率も並べる（確定オッズは参考）。
出力: data/neighbors.parquet（対象・期間・券種・馬番の差・同じ枠か・組の数・確率の合計・当たり・払戻の合計）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import pool_features as features  # noqa: E402
import pool_order  # noqa: E402
import pools  # noqa: E402

TICKETS = ("馬連", "ワイド", "枠連")


def padded(entries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.sort(entries["race_id"].unique())
    odds, frames = np.full((len(ids), features.HORSES), np.nan), np.zeros((len(ids), features.HORSES), dtype=int)
    row, column = np.searchsorted(ids, entries["race_id"]), entries["horse_no"].to_numpy(int) - 1
    odds[row, column], frames[row, column] = entries["final_win"].to_numpy(float), entries["frame"].to_numpy(int)
    return ids, odds, frames


def main() -> None:
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[(races["date"] < base.FINAL_FROM) & (races["target"] != base.OTHER)]
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "finish", "final_win"])
    entries = entries[(entries["final_win"] > 0) & (entries["finish"] > 0) & (entries["horse_no"] <= features.HORSES)].merge(races, on="race_id")
    payouts, sold = pd.read_parquet(base.DATA / "payouts.parquet"), pd.read_parquet(base.DATA / "sold.parquet")
    parts = []
    for target in base.TARGETS:
        mine = entries[entries["target"] == target]
        ids, odds, frames = padded(mine)
        date = mine.drop_duplicates("race_id").set_index("race_id")["date"].reindex(ids)
        period = np.array([base.period_of(target, one) for one in date])
        strength, power = pools.shares(odds), pool_order.powers()[target]
        paid = features.paid_places((strength > 0).sum(axis=1))
        for ticket in TICKETS:
            on_sale = np.isin(ids, sold.loc[(sold["ticket"] == ticket) & (sold["sold"] == 1), "race_id"])
            pay = payouts[(payouts["ticket"] == ticket) & (payouts["a"] > 0) & payouts["race_id"].isin(set(ids))]
            size = features.FRAMES if ticket == "枠連" else features.HORSES
            paid_grid = np.zeros((len(ids), size, size))
            paid_grid[np.searchsorted(ids, pay["race_id"]), pay["a"].to_numpy(int) - 1, pay["b"].to_numpy(int) - 1] = pay["payout"].to_numpy(float) / 100
            for first in range(0, len(ids), 400):
                rows = np.arange(first, min(first + 400, len(ids)))
                rows = rows[on_sale[rows]]
                p = features.market(ticket, strength[rows], frames[rows], paid[rows], power)
                keep = np.triu(np.ones((size, size), dtype=bool), 0 if ticket == "枠連" else 1)
                race, a, b = np.nonzero((p > 0) & keep)
                same = frames[rows][race, a] == frames[rows][race, b] if ticket != "枠連" else a == b
                parts.append(pd.DataFrame({"target": target, "period": period[rows][race], "ticket": ticket, "gap": b - a, "same": same, "p": p[race, a, b], "paid": paid_grid[rows][race, a, b]}))
    table = pd.concat(parts)
    table["hit"] = (table["paid"] > 0).astype(int)
    out = table.groupby(["target", "period", "ticket", "gap", "same"], as_index=False).agg(n=("p", "size"), p=("p", "sum"), hit=("hit", "sum"), paid=("paid", "sum"))
    out.to_parquet(pool_paths.DATA / "neighbors.parquet", index=False)
    out["比"], out["z"], out["回収率"] = out["hit"] / out["p"], (out["hit"] - out["p"]) / np.sqrt(out["p"]), out["paid"] / out["n"]
    pd.set_option("display.width", 200)
    print(out[(out["gap"] <= 4)].round(3).to_string())


if __name__ == "__main__":
    main()
