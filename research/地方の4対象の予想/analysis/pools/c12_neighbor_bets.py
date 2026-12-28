"""馬番の近い組は、買う時刻のオッズで割安か（ばんえいと南関東）。

    uv run python "research/地方の4対象の予想/analysis/pools/c12_neighbor_bets.py"

組の中の「隣どうし」の数（2頭の券種は 0 か 1、3頭の券種は 0・1・2）と、14 分前からの確定オッズの見込みの帯で分けて、全部買ったときの回収率を出す。払戻は確定。枠の券種は、枠番が隣どうし（または同じ枠）か。
長い期間（2019 年〜。確定オッズの帯。参考）も並べて、偶然でないかを見る。
出力: 隣どうしの組.csv。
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

BANDS = [0, 10, 30, 100, 300, np.inf]
TICKETS = ("枠連", "馬連", "馬単", "ワイド", "3連複", "3連単")


def neighbors(table: pd.DataFrame, ticket: str) -> np.ndarray:
    a, b, c = (table[name].to_numpy(int) for name in "abc")
    if ticket in base.FRAME_TICKETS:
        return (np.abs(a - b) <= 1).astype(int)
    count = (np.abs(a - b) == 1).astype(int)
    return count if base.SIZE[ticket] == 2 else count + (np.abs(b - c) == 1) + (np.abs(a - c) == 1)


def main() -> None:
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[races["date"] < base.FINAL_FROM]
    payouts = pd.read_parquet(base.DATA / "payouts.parquet")
    rows = []
    for target in (base.BANEI, base.SOUTH):
        dates = races[races["target"] == target].set_index("race_id")["date"]
        for ticket in TICKETS:
            sources = {"14分前からの見込み": pd.read_parquet(pool_paths.DATA / f"payout-{target}-K14-{ticket}.parquet").query("not refund").rename(columns={"odds_hat": "seen"})}
            if ticket != "3連単":
                final = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(dates.index[dates >= "2019-01-01"]))])
                final = final.merge(payouts[(payouts["ticket"] == ticket) & (payouts["a"] > 0)][["race_id", "a", "b", "c", "payout"]], on=["race_id", "a", "b", "c"], how="left")
                sources["確定（参考）"] = final.assign(payout=final["payout"].fillna(0) / 100, seen=final["odds"])
            for source, table in sources.items():
                period = table["race_id"].map({race: base.period_of(target, date) for race, date in dates.items()})
                near, band = neighbors(table, ticket), pd.cut(table["seen"], BANDS, right=False).astype(str)
                for key, paid in [*table.groupby([period, near, band])["payout"], *[((one, two, "100倍未満"), part) for (one, two), part in table[table["seen"] < 100].groupby([period[table["seen"] < 100], near[table["seen"] < 100]])["payout"]]]:
                    if len(paid) >= 100:
                        rows.append({"対象": target, "オッズの時刻": source, "券種": ticket, "期間": key[0], "隣どうしの数": key[1], "帯": key[2], "組の数": len(paid), "当たり": int((paid > 0).sum()), "回収率": paid.mean(), "標準誤差": paid.std() / np.sqrt(len(paid)), "上位5件を除く": (paid.sum() - paid.nlargest(5).sum()) / len(paid)})
        print(target, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(pool_paths.REPORT / "隣どうしの組.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print((out[out["帯"].isin(["100倍未満", "[0.0, 10.0)", "[10.0, 30.0)"])].pivot_table(index=["対象", "オッズの時刻", "券種", "帯", "隣どうしの数"], columns="期間", values=["回収率", "標準誤差", "組の数"]) * 1).round(3).to_string())


if __name__ == "__main__":
    main()
