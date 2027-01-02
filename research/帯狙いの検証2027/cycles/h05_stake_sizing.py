"""入口 H05: 帯に要る金額を、確定オッズの見積もりで決めると、同じ投資で帯に届く見込みが増えるかを見る。元DB は読まない。予想は使わない（市場だけ）。

    uv run python research/帯狙いの検証2027/cycles/h05_stake_sizing.py

- 今の決まり（市）: 発走10分前の板のオッズ × 余裕 1.25 で帯に要る金額を置き、市場の確率 ÷ 金額の高い順に 1万円まで。
- 低い順（板のまま）: 発走10分前の板のオッズの低い組から、余裕 m で 1万円まで。
- 低い順（見積もり）: 確定オッズの見積もり（板のオッズ・発走10分前の単勝から Harville の式で作ったオッズ・頭数の式。探す期間で当てはめる）の低い組から、余裕 m で 1万円まで。
余裕 m は探す期間（2026-10-04〜11-29）でいちばん良い値を選び、確かめる期間（12-05〜12-20）に当てる。
「帯の見込み」= 買った組のうち、金額 × 確定オッズ が 100万円以上になる組の、確定の市場の確率の合計（1レースあたり。当たり外れの運を含まない）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H05-金額の置き方.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN, VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_pairs import BoardPairs, load_board_pairs  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402

EXPLORE_LAST, CONFIRM_FIRST = np.datetime64("2026-11-29"), np.datetime64("2026-12-05")
_MARGINS = (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.35, 1.5)
#: 見積もりの式を当てはめる組（発走10分前の板のオッズの範囲）と、3連単の払戻率（単勝から作るオッズに掛ける）。
FIT_RANGE, _PAYBACK = (50.0, 10000.0), 0.725


def main() -> None:
    pairs = load_board_pairs(LATE, CACHE)
    race = pairs.race_of_row()
    explore, confirm = pairs.dates <= EXPLORE_LAST, pairs.dates >= CONFIRM_FIRST
    material = _materials(pairs, race)
    beta = _fit(pairs, material, explore[race])
    estimate = np.exp(material @ beta)
    board = pairs.odds10.astype(np.float64)
    rules = {"今の決まり（市・余裕 1.25）": lambda at: market_rule(pairs, at)}
    tables = {name: stake_table(pairs, rule) for name, rule in rules.items()}
    chosen = {}
    sweep = []
    for label, odds in (("低い順（板のまま）", board), ("低い順（見積もり）", estimate)):
        by_margin = {margin: stake_table(pairs, lambda at, odds=odds, margin=margin: low_first(pairs, at, odds, margin)) for margin in _MARGINS}
        sweep += [{"決まり": label, "余裕": margin, "探す期間の帯の見込み（1レース）": round(float(table["帯の見込み"][explore].mean()), 5),
                   "探す期間の投資（1レース）": round(float(table["投資"][explore].mean()))} for margin, table in by_margin.items()]
        best = max(_MARGINS, key=lambda margin: by_margin[margin]["帯の見込み"][explore].mean())
        chosen[label] = best
        tables[f"{label}・余裕 {best}"] = by_margin[best]
    text = ["# H05 金額の置き方（確定オッズの見積もりで帯に要る金額を決める。市場だけ・3連単）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {pairs.race_count}（探す期間 {int(explore.sum())}・確かめる期間 {int(confirm.sum())}）。", "",
            f"見積もりの式（探す期間。確定の市場の確率で重み付け）: log 確定 = {beta[0]:.4f} + {beta[1]:.4f}×log 板 + {beta[2]:.4f}×log 単勝から作ったオッズ + {beta[3]:.4f}×log 頭数", "",
            "## 1. 余裕ごとの、探す期間の帯の見込み（これで余裕を選んだ）", "", pd.DataFrame(sweep).to_markdown(index=False), "",
            "## 2. 期間ごとの成績（1レース 1万円まで。全レースを買ったとして）", "", _summary(pairs, tables, explore, confirm).to_markdown(index=False), "",
            "## 3. 確かめる期間の、今の決まりとの差（レースごとの帯の見込みの差）", "", _differences(pairs, tables, confirm).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H05-金額の置き方.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _materials(pairs: BoardPairs, race: np.ndarray) -> np.ndarray:
    """見積もりの材料（行, 4）: 1・log 板のオッズ・log 発走10分前の単勝から Harville の式で作ったオッズ・log 頭数。"""
    share = 1.0 / pairs.win10.astype(np.float64)
    share = share / np.nansum(share, axis=1, keepdims=True)
    numbers = pairs.h.astype(np.int64)
    w1, w2, w3 = (share[race, numbers[:, place]] for place in range(3))
    harville = w1 * w2 / np.maximum(1 - w1, 1e-6) * w3 / np.maximum(1 - w1 - w2, 1e-6)
    harville = np.where(np.isfinite(harville) & (harville > 0), harville, _PAYBACK / pairs.odds10.astype(np.float64))
    field = np.isfinite(pairs.win10).sum(axis=1)[race]
    return np.column_stack([np.ones(len(race)), np.log(pairs.odds10.astype(np.float64)), np.log(_PAYBACK / harville), np.log(np.maximum(field, 3))])


def _fit(pairs: BoardPairs, material: np.ndarray, explore: np.ndarray) -> np.ndarray:
    """確定オッズの対数を、材料に当てはめる（探す期間。確定の市場の確率で重み付け = 当たる組の分布で見る）。"""
    board = pairs.odds10.astype(np.float64)
    inside = explore & (board >= FIT_RANGE[0]) & (board < FIT_RANGE[1])
    weight = np.sqrt(pairs.q_final[inside])
    return np.linalg.lstsq(material[inside] * weight[:, None], np.log(pairs.final[inside].astype(np.float64)) * weight, rcond=None)[0]


def market_rule(pairs: BoardPairs, at: int) -> tuple[np.ndarray, np.ndarray]:
    """今の決まり: 板のオッズ × 余裕 1.25 の金額で、市場の確率 ÷ 金額の高い順に積む（入らない組は飛ばす）。"""
    part = slice(int(pairs.starts[at]), int(pairs.starts[at + 1]))
    odds = pairs.odds10[part].astype(np.float64)
    stake = obi_stake(odds, VIRTUAL_MARGIN)
    chance = (1.0 / odds) / (1.0 / odds).sum()
    candidates = np.flatnonzero(stake <= RACE_BUDGET_YEN)
    order = candidates[np.argsort(-(chance[candidates] / stake[candidates]), kind="stable")]
    return fill_race(order, stake, part.start)


def low_first(pairs: BoardPairs, at: int, odds_all: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """オッズ（板か見積もり）の低い組から、余裕 ``margin`` の金額で積む（入らない組は飛ばす）。"""
    part = slice(int(pairs.starts[at]), int(pairs.starts[at + 1]))
    odds = odds_all[part]
    stake = obi_stake(odds, margin)
    candidates = np.flatnonzero(stake <= RACE_BUDGET_YEN)
    order = candidates[np.argsort(odds[candidates], kind="stable")]
    return fill_race(order, stake, part.start)


def fill_race(order: np.ndarray, stake: np.ndarray, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """並びの順に、1レースの予算に入る組だけを積む。（行の番号, 金額）。"""
    rows, stakes, remaining = [], [], float(RACE_BUDGET_YEN)
    for row in order:
        if remaining < UNIT_YEN:
            break
        if stake[row] <= remaining:
            rows.append(row + offset)
            stakes.append(stake[row])
            remaining -= stake[row]
    return np.array(rows, dtype=np.int64), np.array(stakes, dtype=np.float64)


def stake_table(pairs: BoardPairs, rule) -> pd.DataFrame:
    """レースごとの、投資・帯の見込み・市場の見込みの払戻・買った組の数・実際の払戻・実際に帯に届いたか。"""
    rows = []
    for at in range(pairs.race_count):
        picked, stake = rule(at)
        final, chance = pairs.final[picked].astype(np.float64), pairs.q_final[picked]
        back = stake * pairs.payout[picked].astype(np.float64) / UNIT_YEN
        rows.append({"投資": stake.sum(), "帯の見込み": float(chance[stake * final >= OBI_YEN].sum()), "当たる見込み": float(chance.sum()),
                     "市場の見込みの払戻": float((chance * final * stake).sum()), "組": len(picked), "払戻": float(back.sum()), "帯": bool(back.sum() >= OBI_YEN),
                     "的中": bool(back.sum() > 0)})
    return pd.DataFrame(rows)


def _summary(pairs: BoardPairs, tables: dict[str, pd.DataFrame], explore: np.ndarray, confirm: np.ndarray) -> pd.DataFrame:
    rows = []
    for title, inside in (("探す期間", explore), ("確かめる期間", confirm)):
        for name, table in tables.items():
            part = table[inside]
            rows.append({"期間": title, "決まり": name, "レース": len(part), "1レースの投資": round(part["投資"].mean()), "1レースの組": round(part["組"].mean(), 1),
                         "帯の見込み（1レース）": round(part["帯の見込み"].mean(), 5), "帯の見込み（100万円あたり）": round(part["帯の見込み"].sum() / part["投資"].sum() * 1e6, 3),
                         "当たった組が帯に届く見込み": round(part["帯の見込み"].sum() / part["当たる見込み"].sum(), 3),
                         "市場の見込みの回収率": round(part["市場の見込みの払戻"].sum() / part["投資"].sum(), 3),
                         "実際の的中": int(part["的中"].sum()), "実際の帯": int(part["帯"].sum()), "実際の回収率": round(part["払戻"].sum() / part["投資"].sum(), 3)})
    return pd.DataFrame(rows)


def _differences(pairs: BoardPairs, tables: dict[str, pd.DataFrame], confirm: np.ndarray) -> pd.DataFrame:
    names = list(tables)
    base = tables[names[0]]
    rows = []
    for name in names[1:]:
        gain = (tables[name]["帯の見込み"] - base["帯の見込み"]).to_numpy()[confirm]
        row = day_mean_interval(gain, pairs.dates[confirm])
        rows.append({"決まり": name, **{key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
