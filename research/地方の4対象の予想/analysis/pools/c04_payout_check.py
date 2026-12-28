"""確定の払戻の見込み（c02 の出力）が、どのくらい当たるかを数える。

    uv run python "research/地方の4対象の予想/analysis/pools/c04_payout_check.py" 14 12

- 全部の組: |log(確定オッズ ÷ 見込み)| の中央（売れている組ほど重く。重みは 1 ÷ 確定オッズ）と、log の平均（偏り）。
- 当たった組: 払戻の合計 ÷ 見込みの合計。odds_hat（当たりの直しの前）と payout_hat（直したあと）を並べる。1 より小さければ、見込みが高すぎる。
- 素朴な見込み: 買う時刻に見えているもの（単勝・枠連はそのオッズ。ほかは、単勝の割合と着順の指数から作った割合で払戻率を割ったもの）。
- 当たりの直しの、オッズの帯ごとの合い方も出す。確定オッズは答え合わせにだけ使う。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import common  # noqa: E402
import pool_deck  # noqa: E402
import pool_order  # noqa: E402

BANDS = [0, 3, 10, 30, 100, 300, 1000, np.inf]
# ワイドは当たりが3組あるので、割合の合計1に対する払戻率は 3 で割る
RATE = {"単勝": 0.788, "複勝": 0.788, "枠連": 0.745, "枠単": 0.747, "馬連": 0.746, "馬単": 0.748, "ワイド": 0.745 / 3, "3連複": 0.723, "3連単": 0.725}


def naive(ticket: str, table: pd.DataFrame, deck: pool_deck.Deck, power: dict[str, float]) -> np.ndarray:
    """買う時刻に見えているものだけの、学ばない見込み。"""
    race = pd.Index(deck.race_id).get_indexer(table["race_id"])
    a, b = table["a"].to_numpy(int) - 1, table["b"].to_numpy(int) - 1
    if ticket in ("単勝", "複勝"):
        return (deck.win if ticket == "単勝" else deck.place_low)[race, a]
    if ticket == "枠連":
        return deck.bracket[race, a, b]
    out = np.empty(len(table))
    table = table.assign(race=race)
    import pool_features as features
    use = features.board(deck.win, np.full_like(deck.win, np.nan), np.full_like(deck.win, np.nan), np.full_like(deck.bracket, np.nan), None, deck.frames)
    first = fit.design(ticket, table.sort_values("race", kind="stable"), use, power)[:, 0]
    out[np.argsort(race, kind="stable")] = RATE[ticket] / np.exp(first)
    return out


def summary(ticket: str, table: pd.DataFrame, guess: np.ndarray) -> dict[str, float]:
    good = np.isfinite(guess) & (guess > 0)
    ratio, weight = np.log(table["odds"].to_numpy()[good] / guess[good]), 1.0 / table["odds"].to_numpy()[good]
    order = np.argsort(np.abs(ratio))
    middle = np.abs(ratio)[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]
    hit = good & (table["payout"].to_numpy() > 0)
    paid = table["payout"].to_numpy()[hit]
    return {"外れの中央": middle, "偏り": np.average(ratio, weights=weight), "当たりの数": int(hit.sum()), "当たりの払戻÷見込み（平均の比）": (paid / guess[hit]).mean() if hit.any() else np.nan,
            "当たりの払戻÷見込み（合計の比）": paid.sum() / guess[hit].sum() if hit.any() else np.nan}


def main() -> None:
    common.lower_priority()
    rows, bands = [], []
    for target in base.TARGETS:
        for minutes in [int(value) for value in sys.argv[1:]] or pool_deck.MINUTES:
            deck = pool_deck.load(target, minutes)
            for ticket in base.TICKETS:
                path = pool_paths.DATA / f"payout-{target}-K{minutes}-{ticket}.parquet"
                if not path.exists():
                    continue
                table = pd.read_parquet(path)
                table = table[np.isfinite(table["odds"]) & ~table["refund"]].reset_index(drop=True)
                date = table["race_id"].str[:4] + "-" + table["race_id"].str[4:6] + "-" + table["race_id"].str[6:8]
                simple = naive(ticket, table, deck, pool_order.powers()[target])
                for period in ("作る", "選ぶ"):
                    first, end = base.PERIODS[target][period]
                    inside = ((date >= first) & (date < end)).to_numpy()
                    part = table[inside]
                    if part.empty:
                        continue
                    for name, guess in (("素朴", simple[inside]), ("確定オッズの見込み", part["odds_hat"].to_numpy(float)), ("払戻の見込み", part["payout_hat"].to_numpy(float))):
                        rows.append({"対象": target, "分前": minutes, "券種": ticket, "期間": period, "見込み": name, "レース": part["race_id"].nunique(), **summary(ticket, part, guess)})
                    hits = part[part["payout"] > 0]
                    grouped = (hits["payout"] / hits["payout_hat"]).groupby(pd.cut(hits["payout_hat"], BANDS, right=False), observed=True).agg(["size", "mean"])
                    bands += [{"対象": target, "分前": minutes, "券種": ticket, "期間": period, "帯": str(band), "当たり": int(row["size"]), "比": row["mean"]} for band, row in grouped.iterrows()]
            print(target, minutes, flush=True)
    pd.DataFrame(rows).to_csv(pool_paths.REPORT / "払戻の見込みの当たり具合.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bands).to_csv(pool_paths.REPORT / "払戻の見込みの当たり具合-帯ごと.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
