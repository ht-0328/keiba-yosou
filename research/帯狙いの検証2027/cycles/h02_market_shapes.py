"""入口 H02: 3連単の市場の中で、人気の並び × オッズの帯ごとの回収率を数え、前の期間で回収率の高かった形が後の期間でも高いかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h02_market_shapes.py

形 = 1〜3着に置いた馬の人気の段（1・2・3・4〜5・6〜8・9以下）の並び × オッズの帯（100〜300倍・300〜1,000倍）。確定オッズと確定の人気で数える。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H02-市場の形ごとの回収率.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, FIRST_YEAR, LAST_YEAR, OUT  # noqa: E402

#: 人気の段の境目（1・2・3・4〜5・6〜8・9以下）と、その呼び名。
_POP_EDGES = np.array([1, 2, 3, 4, 6, 9])
_POP_NAMES = ["1", "2", "3", "4〜5", "6〜8", "9〜"]
#: オッズの帯（倍）。
_ODDS_EDGES = np.array([100.0, 300.0, 1000.0])
_ODDS_NAMES = ["100〜300倍", "300〜1000倍"]
#: 選ぶ期間と、当てる期間。選ぶ線（組の数と回収率）。
_DESIGN, _CHECK = range(2015, 2021), range(2021, 2027)
_MIN_COMBOS, _MIN_RETURN = 50_000, 0.85
_DRAWS, _SEED = 4000, 20270101


def main() -> None:
    cache = ComboYearCache(COMBOS, CACHE)
    cells, days = [], []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        combos = cache.load(year)
        shape, inside = _shape(combos.odds.astype(np.float64), combos.pop.astype(np.int64))
        pay = combos.payout.astype(np.float64) / 100.0
        size = len(_POP_NAMES) ** 3 * len(_ODDS_NAMES)
        cells.append(pd.DataFrame({"年": year, "形": np.arange(size), "組の数": np.bincount(shape[inside], minlength=size),
                                   "払戻": np.bincount(shape[inside], weights=pay[inside], minlength=size)}))
        days.append((year, combos.dates[combos.race_of_row()[inside]], shape[inside], pay[inside]))
        print(year, flush=True)
    cells = pd.concat(cells, ignore_index=True)
    design = cells[cells["年"].isin(_DESIGN)].groupby("形")[["組の数", "払戻"]].sum()
    check = cells[cells["年"].isin(_CHECK)].groupby("形")[["組の数", "払戻"]].sum()
    table = pd.DataFrame({"形": [_name(shape) for shape in design.index], "選ぶ期間の組": design["組の数"], "選ぶ期間の回収率": (design["払戻"] / design["組の数"]).round(3),
                          "当てる期間の組": check["組の数"], "当てる期間の回収率": (check["払戻"] / check["組の数"]).round(3)})
    picked = design.index[(design["組の数"] >= _MIN_COMBOS) & (design["払戻"] / design["組の数"] >= _MIN_RETURN)].to_numpy()
    text = ["# H02 3連単の市場の、形（人気の並び × オッズの帯）ごとの回収率（確定オッズ・確定の人気。100円ずつ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"選ぶ期間 {_DESIGN[0]}〜{_DESIGN[-1]}年、当てる期間 {_CHECK[0]}〜{_CHECK[-1]}年（2026年は9月まで）。選ぶ線: 組の数 {_MIN_COMBOS:,} 以上・回収率 {_MIN_RETURN:.0%} 以上。", "",
            "## 1. 選んだ形をまとめて当てたとき", "", _union(days, picked).to_markdown(index=False), "",
            f"選んだ形の数: {len(picked)}", "", "## 2. 選んだ形", "", table.loc[picked].sort_values("選ぶ期間の回収率", ascending=False).to_markdown(index=False), "",
            "## 3. 選ぶ期間の回収率の上位と下位（組の数が線以上の形）", "",
            table[table["選ぶ期間の組"] >= _MIN_COMBOS].sort_values("選ぶ期間の回収率", ascending=False).head(25).to_markdown(index=False), "",
            table[table["選ぶ期間の組"] >= _MIN_COMBOS].sort_values("選ぶ期間の回収率").head(15).to_markdown(index=False), "",
            "## 4. 1着の馬の人気の段 × オッズの帯（まとめ）", "", _by_first(cells).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H02-市場の形ごとの回収率.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text[:14]))
    print("\n".join(text[-3:]))


def _shape(odds: np.ndarray, pop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """（行ごとの形の番号, オッズの帯の中にあるか）。形 = ((1着の段 × 6 + 2着の段) × 6 + 3着の段) × 2 + オッズの帯。"""
    level = np.searchsorted(_POP_EDGES, pop, side="right") - 1
    band = np.searchsorted(_ODDS_EDGES, odds, side="right") - 1
    inside = (band >= 0) & (band < len(_ODDS_NAMES)) & (pop > 0).all(axis=1)
    shape = ((level[:, 0] * 6 + level[:, 1]) * 6 + level[:, 2]) * len(_ODDS_NAMES) + np.clip(band, 0, len(_ODDS_NAMES) - 1)
    return shape, inside


def _name(shape: int) -> str:
    band, rest = shape % len(_ODDS_NAMES), shape // len(_ODDS_NAMES)
    return f"{_POP_NAMES[rest // 36]}→{_POP_NAMES[rest // 6 % 6]}→{_POP_NAMES[rest % 6]} {_ODDS_NAMES[band]}"


def _union(days: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], picked: np.ndarray) -> pd.DataFrame:
    """選んだ形をまとめた回収率と、同じ期間の 100〜1,000倍の全体、その差（開催日を単位に引き直した 90% の幅）。"""
    rows = []
    for title, years in (("選ぶ期間", _DESIGN), ("当てる期間", _CHECK)):
        parts = []
        for year, date, shape, pay in days:
            if year not in years:
                continue
            chosen = np.isin(shape, picked)
            parts.append(pd.DataFrame({"day": date, "n": 1.0, "pay": pay, "n_in": chosen.astype(np.float64), "pay_in": pay * chosen}).groupby("day").sum())
        by_day = pd.concat(parts).to_numpy()
        draws = np.random.default_rng(_SEED).integers(0, len(by_day), size=(_DRAWS, len(by_day)))
        totals = by_day[draws].sum(axis=1)
        inside, whole = totals[:, 3] / totals[:, 2], totals[:, 1] / totals[:, 0]
        total = by_day.sum(axis=0)
        rows.append({"期間": title, "選んだ形の組": int(total[2]), "選んだ形の回収率": round(total[3] / total[2], 4), "その幅（下）": round(float(np.percentile(inside, 5)), 4),
                     "その幅（上）": round(float(np.percentile(inside, 95)), 4), "全体（100〜1,000倍）の回収率": round(total[1] / total[0], 4),
                     "差の幅（下）": round(float(np.percentile(inside - whole, 5)), 4), "差の幅（上）": round(float(np.percentile(inside - whole, 95)), 4)})
    return pd.DataFrame(rows)


def _by_first(cells: pd.DataFrame) -> pd.DataFrame:
    frame = cells.assign(一着の人気=[_POP_NAMES[shape // len(_ODDS_NAMES) // 36] for shape in cells["形"]], オッズ=[_ODDS_NAMES[shape % len(_ODDS_NAMES)] for shape in cells["形"]],
                         期間=np.where(cells["年"].isin(_DESIGN), "選ぶ期間", "当てる期間"))
    table = frame.groupby(["期間", "オッズ", "一着の人気"], sort=False)[["組の数", "払戻"]].sum().reset_index()
    table["回収率"] = (table["払戻"] / table["組の数"]).round(3)
    return table.pivot_table(index=["オッズ", "一着の人気"], columns="期間", values="回収率").reset_index()


if __name__ == "__main__":
    main()
