"""買う時刻の単勝・複勝・枠連（・馬連）を合わせて、勝つ確率を読む式を、四半期ごとにそれより前のレースだけで決める（材料を使わない、市場だけの予想）。

    uv run python "research/地方の4対象の予想/analysis/pools/c05_market_fit.py" 南関東 14

- 式: レースの中の softmax で、log(単勝から読む強さ) と、複勝・枠連・馬連から読む強さとの差の足し算。学ぶレースの選び方（足しのレース・重み）は c02 と同じ。
- 1つ抜いた式（単勝だけ・単勝＋複勝・単勝＋枠連・全部）の、勝ち馬の対数尤度も比べる。
出力: models/market-<対象>-K<分>.json（係数）、data/market-<対象>-K<分>.parquet（race_id・horse_no・p_live（単勝だけの式）・p_market（全部の式））、market-<対象>-K<分>.csv（比べ）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import common  # noqa: E402
import pool_market  # noqa: E402
import pool_payout  # noqa: E402

#: 「全部」は、馬連のあるレースだけ、馬連も入れた式（馬連のあるレースだけで学ぶ）に替えたもの。
SETS = {"単勝": (0,), "単勝＋複勝": (0, 1), "単勝＋枠連": (0, 2), "単勝＋複勝＋枠連": (0, 1, 2)}
BASIC, WHOLE = "単勝＋複勝＋枠連", "全部"


def weight_of(mine: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    return np.where(mine[chosen], fit.FOCUS if (~mine).any() else 1.0, 1.0)


def main() -> None:
    common.lower_priority()
    target, minutes = sys.argv[1], int(sys.argv[2])
    deck, mine = fit.deck_of(target, minutes)
    use = fit.board_of(deck)
    race, horse = np.nonzero(use.strengths["単勝"] > 0)
    x = pool_market.columns(use, race, horse)
    won = (deck.finish[race, horse] == 1).astype(float)
    single = np.bincount(race, weights=won, minlength=len(deck.race_id)) == 1
    quarter = np.array([pool_payout.quarter(date) for date in deck.date])
    predicted = {name: np.full(len(race), np.nan) for name in (*SETS, WHOLE)}
    known = use.has_quinella()
    saved = {}
    for first in fit.QUARTERS:
        chosen = np.flatnonzero((deck.date < first) & single)
        if len(chosen) < 60:
            continue
        pick = np.isin(race, chosen)
        number = np.searchsorted(chosen, race[pick])
        weight = weight_of(mine, chosen)
        for name, columns in SETS.items():
            beta = np.zeros(x.shape[1])
            beta[list(columns)] = fit.fit_share(x[pick][:, columns], number, won[pick], weight)
            rows = quarter[race] == first
            if rows.any():
                predicted[name][rows] = pool_payout.score(x[rows], beta, race[rows], len(deck.race_id))
            if name in ("単勝", BASIC):
                saved.setdefault(first, {})[name] = beta.tolist()
        rows = quarter[race] == first
        predicted[WHOLE][rows] = predicted[BASIC][rows]
        chosen = chosen[known[chosen]]
        if len(chosen) >= fit.FEWEST_QUINELLA:
            pick = np.isin(race, chosen)
            beta = fit.fit_share(x[pick], np.searchsorted(chosen, race[pick]), won[pick], weight_of(mine, chosen))
            saved[first]["馬連あり"] = beta.tolist()
            rows &= known[race]
            predicted[WHOLE][rows] = pool_payout.score(x[rows], beta, race[rows], len(deck.race_id))
    pool_market.path(target, minutes).write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    keep = mine[race] & np.isfinite(predicted["全部"])
    pd.DataFrame({"race_id": deck.race_id[race[keep]], "horse_no": horse[keep] + 1, "p_live": predicted["単勝"][keep], "p_market": predicted["全部"][keep]}).to_parquet(pool_paths.DATA / f"market-{target}-K{minutes}.parquet", index=False)
    rows = []
    for period in ("作る", "選ぶ"):
        first, end = base.PERIODS[target][period]
        inside = keep & single[race] & (won == 1) & (deck.date[race] >= first) & (deck.date[race] < end)
        start = np.log(predicted["単勝"][inside])
        for name in (*SETS, WHOLE):
            value = np.log(predicted[name][inside])
            gap = value - start
            rows.append([target, minutes, period, name, len(value), value.mean(), gap.mean(), gap.mean() / (gap.std(ddof=1) / np.sqrt(len(gap))) if gap.any() else 0.0])
    table = pd.DataFrame(rows, columns=["対象", "分前", "期間", "式", "レース", "対数尤度", "単勝だけとの差", "差÷標準誤差"])
    table.to_csv(pool_paths.REPORT / f"market-{target}-K{minutes}.csv", index=False, encoding="utf-8-sig")
    print(table.round(4).to_string(), "\n最後の係数", saved[fit.QUARTERS[-1]], flush=True)


if __name__ == "__main__":
    main()
