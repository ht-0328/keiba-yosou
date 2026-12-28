"""対象 × 券種 × オッズの帯で、その帯の組を全部買ったときの回収率（控除のほかに、どこが割高・割安か）。

    uv run python "research/地方の4対象の予想/analysis/pools/c08_loss_table.py"

- 買う時刻の表: 14 分前に見えているものから見積もった確定オッズ（odds_hat）の帯と、その順位（人気）で分ける。払戻は確定。作る・選ぶを別々に出す。
- 確定の表（参考）: 確定オッズの帯。発走前のオッズの少ない交流重賞と高知ファイナルは、2020 年からのこちらで傾向を見る。
出力: 損の小ささ.csv（reports/地方の4対象の予想/pools/）。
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
import odds  # noqa: E402

BANDS = [0, 2, 5, 10, 20, 50, 100, 300, 1000, np.inf]
MINUTES = 14
RANKS = [0, 1, 2, 3, 5, 10, 20, 50, 100, np.inf]


def table_of(source: pd.DataFrame, value: str, info: dict) -> list[dict]:
    """帯ごと・人気ごとの、組の数・当たり・回収率・標準誤差・上位5件を除いた回収率。"""
    rank = source.groupby("race_id")[value].rank(method="first")
    out = []
    for kind, key in (("オッズ", pd.cut(source[value], BANDS, right=False)), ("人気", pd.cut(rank, RANKS))):
        for band, paid in source["payout"].groupby(key, observed=True):
            if len(paid) < 50:
                continue
            out.append({**info, "切り口": kind, "帯": str(band), "組の数": len(paid), "当たり": int((paid > 0).sum()), "回収率": paid.mean(), "標準誤差": paid.std() / np.sqrt(len(paid)), "上位5件を除く": (paid.sum() - paid.nlargest(5).sum()) / len(paid)})
    return out


def main() -> None:
    common.lower_priority()
    payouts = pd.read_parquet(base.DATA / "payouts.parquet")
    payouts = payouts[payouts["a"] > 0]
    rows = []
    for target in base.TARGETS:
        for period in ("作る", "選ぶ"):
            first, end = base.PERIODS[target][period]
            for ticket in base.TICKETS:
                info = {"対象": target, "期間": period, "券種": ticket}
                path = pool_paths.DATA / f"payout-{target}-K{MINUTES}-{ticket}.parquet"
                if path.exists():
                    live = pd.read_parquet(path, columns=["race_id", "odds_hat", "payout", "refund"])
                    live = live[~live["refund"]]
                    date = live["race_id"].str[:4] + "-" + live["race_id"].str[4:6] + "-" + live["race_id"].str[6:8]
                    rows += table_of(live[(date >= first) & (date < end)], "odds_hat", {**info, "オッズの時刻": "14分前からの見込み"})
                final = odds.final(ticket, target, period)
                if len(final):
                    final = final.merge(payouts[payouts["ticket"] == ticket][["race_id", "a", "b", "c", "payout"]], on=["race_id", "a", "b", "c"], how="left")
                    final["payout"] = final["payout"].fillna(0) / 100
                    rows += table_of(final, "odds", {**info, "オッズの時刻": "確定（参考）"})
        print(target, flush=True)
    pd.DataFrame(rows).to_csv(pool_paths.REPORT / "損の小ささ.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
