"""複勝の当たる確率を、複勝の売れ方（下限・上限のオッズ）も入れて当て直すと、選ぶ馬が良くなるかを確かめる。

    python c12_place.py

- 学ぶ: 南関東と交流重賞の 2019 年からの確定オッズ（その年より前だけ）。3着以内に入ったかを、単勝から作った3着以内の確率・複勝の下限・上限・頭数・中央馬かで当てる。
- 値段: 的中したときの払戻は下限より高いことが多いので、下限と上限から払戻の平均も学ぶ。期待値 = 確率 × 払戻の見込み。
- 当てる: 交流重賞の 確定・14 分前・12 分前。比べる相手は、単勝から作った確率だけで選ぶ形（いまの候補）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import g_common as g
from g_common import base, common

import money
import tickets
from c09_catalog import by_value, measure, settled_board, top

POWERS = (0.8, 0.75)


def place_probability(win: np.ndarray) -> np.ndarray:
    order = tickets.order_table(1 / win, *POWERS)
    return order.sum(axis=(1, 2)) + order.sum(axis=(0, 2)) + order.sum(axis=(0, 1))


def past_rows() -> pd.DataFrame:
    """南関東と交流重賞の確定オッズ（8 頭以上のレース。研究の期間だけ）。"""
    path = g.DATA / "place-past.parquet"
    if not g.stale(path, base.DATA / "final-単勝.parquet"):
        return pd.read_parquet(path)
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[races["target"].isin([base.SOUTH, base.GRADED]) & (races["date"] >= "2019-01-01") & (races["date"] < g.RESEARCH_END)]
    ids = set(races["race_id"])
    win = pd.read_parquet(base.DATA / "final-単勝.parquet").rename(columns={"odds": "win"})[["race_id", "a", "win"]]
    low = pd.read_parquet(base.DATA / "final-複勝.parquet").rename(columns={"odds": "low"})[["race_id", "a", "low"]]
    table = win[win["race_id"].isin(ids)].merge(low, on=["race_id", "a"])
    table = table[table.groupby("race_id")["a"].transform("size") >= 8].sort_values(["race_id", "a"])
    table["base_p"] = np.concatenate([place_probability(part["win"].to_numpy(float)) for _, part in table.groupby("race_id", sort=True)])
    paid = pd.read_parquet(base.DATA / "payouts.parquet")
    paid = paid[paid["ticket"] == "複勝"][["race_id", "a", "payout"]]
    table = table.merge(paid, on=["race_id", "a"], how="left")
    table.to_parquet(path, index=False)
    return table


def columns(p: pd.Series, low: pd.Series) -> np.ndarray:
    logit = np.log(p.clip(1e-4, 1 - 1e-4) / (1 - p.clip(1e-4, 1 - 1e-4)))
    return np.column_stack([np.ones(len(p)), logit, np.log(low), logit * np.log(low)])


def fit(past: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x, y = columns(past["base_p"], past["low"]), past["payout"].notna().to_numpy(float)

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        p = 1 / (1 + np.exp(-(x @ beta)))
        return -np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)), x.T @ (p - y)

    hit = past[past["payout"].notna()]
    ratio = np.linalg.lstsq(np.column_stack([np.ones(len(hit)), np.log(hit["low"])]), np.log(hit["payout"] / 100), rcond=None)[0]
    return minimize(loss, np.array([0.0, 1.0, 0.0, 0.0]), jac=True, method="BFGS").x, ratio


def main() -> None:
    common.lower_priority()
    past, rows, scores = past_rows(), [], []
    for moment in ("確定", "14", "12"):
        done = settled_board(moment)
        place = done[done["ticket"] == "複勝"].copy()
        place = place[place["price"] > 0]
        parts = []
        for year, part in place.groupby(place["race_id"].str[:4]):
            beta, ratio = fit(past[past["race_id"].str[:4] < year] if year > "2019" else past)
            x = columns(part["pm"], part["price"])
            parts.append(part.assign(p2=1 / (1 + np.exp(-(x @ beta))), pay2=np.exp(ratio[0] + ratio[1] * np.log(part["price"]))))
        place = pd.concat(parts)
        place["ev2"], place["hit"] = place["p2"] * place["pay2"], (place["payout"] > 0).astype(float)
        for column in ("pm", "p2"):
            p = place[column].clip(1e-4, 1 - 1e-4)
            place[f"ll_{column}"] = place["hit"] * np.log(p) + (1 - place["hit"]) * np.log(1 - p)
        picked = place["race_id"] >= "20240701"
        scores.append([moment, *[f"{place.loc[mask, name].mean():.4f}" for mask in (~picked, picked) for name in ("ll_pm", "ll_p2")]])
        for name, bets in {"今の候補（市場だけ・期待値・50%以上）": by_value(place, 0.5, 1, "pm", "ev_market"), "複勝の売れ方も入れる・確率の順": top(place, "p2", 1), "複勝の売れ方も入れる・期待値（50%以上）": by_value(place, 0.5, 1, "p2", "ev2"),
                           "複勝の売れ方も入れる・期待値（35%以上）": by_value(place, 0.35, 1, "p2", "ev2"), "複勝の売れ方も入れる・期待値（65%以上）": by_value(place, 0.65, 1, "p2", "ev2"), "市場だけ・期待値（65%以上）": by_value(place, 0.65, 1, "pm", "ev_market"),
                           "複勝の下限オッズがいちばん低い馬": top(place.assign(cheap=-place["price"]), "cheap", 1)}.items():
            rows.append({"時刻": moment if moment == "確定" else f"K{moment}", "予想": "複勝の当て直し", **measure(name, bets)})
    table = pd.DataFrame(rows)
    table.to_csv(g.DATA / "place-tries.csv", index=False, encoding="utf-8-sig")
    show = [[row.時刻, row.形, common.pct(row.作る的中), common.pct(row.作る回収), f"{row.作る下 * 100:.0f}〜{row.作る上 * 100:.0f}", row.作るレース, common.pct(row.選ぶ的中), common.pct(row.選ぶ回収), f"{row.選ぶ下 * 100:.0f}〜{row.選ぶ上 * 100:.0f}", common.pct(row.選ぶ上位5除く)] for row in table.itertuples()]
    lines = ["# 複勝の当て直し", "", common.table(["時刻", "作る 市場だけ", "作る 売れ方も", "選ぶ 市場だけ", "選ぶ 売れ方も"], scores), "", "（馬ごとの対数尤度。0 に近いほど良い）", "",
             common.table(["時刻", "形", "作る 的中", "回収率", "幅", "レース", "選ぶ 的中", "回収率", "幅", "上位5件除く"], show)]
    g.write(g.OUT / "08-複勝の当て直し.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
