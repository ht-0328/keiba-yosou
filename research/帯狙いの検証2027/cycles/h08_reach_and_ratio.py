"""入口 H08: 金額の置き方（H05）と発走前の比（H06）を1つの買い方にまとめた「市3」「合3」を、今の決まりと比べる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h08_reach_and_ratio.py

- 組の確率: 市3 は発走前の市場、合3 は発走前の市場 × 比^0.25（レースで合計 1）。比は、当時の通知が保存した予想の「予想 ÷ 市場」（1着の比 × 2・3着の馬の3着以内の比）。
- 金額: 100万円 × 余裕 1.15 ÷ 発走前のオッズ（100円単位に切り上げ）。
- 並べる順: 確率 × 帯に届く割合 ÷ 金額。届く割合は、発走前のオッズの帯ごとに、探す期間（2026-10-04〜11-29）で数える。
- 買うレースの線: 探す期間で、1開催日あたり2レースになる値（合3 の「確率 × 届く割合」の合計）。
「帯の見込み（市場）」は、買った組のうち 金額 × 確定オッズ が 100万円以上になる組の、確定の市場の確率の合計（予想を信じない数え方）。
「帯の見込み（比）」は、同じものを、確定の市場 × 比^0.25 の確率で数えたもの（H06 が正しければ、の数え方）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H08-届く割合と比の買い方.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, RACES_PER_DAY, SECOND_FLOOR, SECOND_MAX_ODDS, VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import FORECASTS, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.analysis.pre_race_combos import PreRaceCombos  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import normalized, settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402

_EXPLORE_LAST, _CONFIRM_FIRST = np.datetime64("2026-11-29"), np.datetime64("2026-12-05")
#: 固定した値（2027-01-01）: 比の重み（H06）、余裕（H05）、届く割合を数える発走前のオッズの帯。
RATIO_WEIGHT, MARGIN = 0.25, 1.15
REACH_EDGES = (0.0, 150.0, 200.0, 300.0, 500.0, 1000.0, 3000.0, np.inf)
#: 仮想運用の「合2」の合わせた確率の重み（市場・予想の Harville・比）。
_BLEND = (0.63214, 0.37327, 0.80971)
_FLOOR = 1e-12


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    combos, final, dropped = PreRaceCombos(LATE, FORECASTS).build()
    starts, race = combos.starts, combos.race_of_row()
    odds = combos.odds.astype(np.float64)
    q10 = combos.q.astype(np.float64)
    q_final = normalized(np.where(final > 0, 1.0 / np.maximum(final, _FLOOR), 0.0), starts)
    tilt = np.exp(RATIO_WEIGHT * combos.lr.astype(np.float64))
    p_pre, p_ref = normalized(q10 * tilt, starts), normalized(q_final * tilt, starts)
    blend = normalized(np.exp(_BLEND[0] * np.log(q10) + _BLEND[1] * np.log(np.maximum(combos.hv, _FLOOR)) + _BLEND[2] * combos.lr), starts)
    explore, confirm = combos.dates <= _EXPLORE_LAST, combos.dates >= _CONFIRM_FIRST
    stake15, stake25 = obi_stake(odds, MARGIN), obi_stake(odds, VIRTUAL_MARGIN)
    reach = _reach(odds, stake15, final, q_final, explore[race])
    reach_row = reach[np.searchsorted(REACH_EDGES, odds, side="right") - 1]
    rules = {
        "今の決まり（市・余裕 1.25）": (q10 / stake25, stake25, np.ones(len(odds), dtype=bool)),
        "合2（仮想運用。期待値 1.2 以上・1,000倍未満）": (blend / stake25, stake25, (blend * odds >= SECOND_FLOOR) & (odds < SECOND_MAX_ODDS)),
        "低い順・余裕 1.15（H05）": (-odds, stake15, np.ones(len(odds), dtype=bool)),
        "市3（市場 × 届く割合 ÷ 金額）": (q10 * reach_row / stake15, stake15, np.ones(len(odds), dtype=bool)),
        "合3（市場 × 比^0.25 × 届く割合 ÷ 金額）": (p_pre * reach_row / stake15, stake15, np.ones(len(odds), dtype=bool)),
    }
    measures = {"市場": q_final, "比": p_ref}
    tables = {name: settle_races(combos, final, score, stake, allowed, measures) for name, (score, stake, allowed) in rules.items()}
    value = _race_value(combos, tables["合3（市場 × 比^0.25 × 届く割合 ÷ 金額）"]["picked"], p_pre * reach_row)
    line = _line(value[explore], combos.dates[explore])
    text = ["# H08 届く割合と比をまとめた買い方（市3・合3）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {combos.race_count}（探す期間 {int(explore.sum())}・確かめる期間 {int(confirm.sum())}）。除いたレース: {dropped}。", "",
            "## 1. 発走前のオッズの帯ごとの、帯に届く割合（探す期間・余裕 1.15・確定の市場の確率で重み付け）", "",
            pd.DataFrame({"発走前のオッズ（以上）": REACH_EDGES[:-1], "届く割合": np.round(reach, 3)}).to_markdown(index=False), "",
            "## 2. 全レースを 1万円まで買ったとして（期間ごと）", "", _summary(tables, explore, confirm).to_markdown(index=False), "",
            "## 3. 確かめる期間の、レースごとの帯の見込み（市場）の差", "", _differences(combos, tables, confirm).to_markdown(index=False), "",
            "## 4. 比の効き目の診断（確定の市場 × 比^0.25 の、当たった組の対数の確率の、確定の市場そのままとの差）", "",
            _ratio_check(combos, q_final, p_ref, explore, confirm).to_markdown(index=False), "",
            f"## 5. 買うレースの線（合3 の「確率 × 届く割合」の合計。探す期間で1開催日あたり {RACES_PER_DAY:g} レース）: {line:.5f}", "",
            _line_table(tables["合3（市場 × 比^0.25 × 届く割合 ÷ 金額）"], value, line, combos.dates, explore, confirm).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H08-届く割合と比の買い方.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _reach(odds: np.ndarray, stake: np.ndarray, final: np.ndarray, q_final: np.ndarray, explore: np.ndarray) -> np.ndarray:
    """発走前のオッズの帯ごとの、帯に届く割合（確定の市場の確率で重み付け）。1レースの上限で買えない組は数えない。"""
    band = np.searchsorted(REACH_EDGES, odds, side="right") - 1
    inside = explore & (stake <= RACE_BUDGET_YEN)
    reached = np.bincount(band[inside], weights=(q_final * (stake * final >= OBI_YEN))[inside], minlength=len(REACH_EDGES) - 1)
    total = np.bincount(band[inside], weights=q_final[inside], minlength=len(REACH_EDGES) - 1)
    return reached / np.maximum(total, _FLOOR)


def _summary(tables: dict[str, pd.DataFrame], explore: np.ndarray, confirm: np.ndarray) -> pd.DataFrame:
    rows = []
    for title, inside in (("探す期間", explore), ("確かめる期間", confirm)):
        for name, table in tables.items():
            part = table[inside]
            bought = part[part["投資"] > 0]
            invested = max(float(part["投資"].sum()), 1.0)
            rows.append({"期間": title, "決まり": name, "買ったレース": len(bought), "1レースの投資": round(bought["投資"].mean()) if len(bought) else 0,
                         "1レースの組": round(bought["組"].mean(), 1) if len(bought) else 0,
                         "帯の見込み（市場・100万円あたり）": round(part["帯の見込み（市場）"].sum() / invested * 1e6, 3),
                         "見込みの回収率（市場）": round(part["見込みの払戻（市場）"].sum() / invested, 3),
                         "帯の見込み（比・100万円あたり）": round(part["帯の見込み（比）"].sum() / invested * 1e6, 3),
                         "見込みの回収率（比）": round(part["見込みの払戻（比）"].sum() / invested, 3),
                         "実際の的中": int(part["的中"].sum()), "実際の帯": int(part["帯"].sum()), "実際の回収率": round(part["払戻"].sum() / invested, 3)})
    return pd.DataFrame(rows)


def _differences(combos, tables: dict[str, pd.DataFrame], confirm: np.ndarray) -> pd.DataFrame:
    names = list(tables)
    pairs = [(names[3], names[0]), (names[4], names[0]), (names[4], names[3]), (names[4], names[2])]
    rows = []
    for name, base in pairs:
        for measure in ("市場", "比"):
            gain = (tables[name][f"帯の見込み（{measure}）"] - tables[base][f"帯の見込み（{measure}）"]).to_numpy()[confirm]
            row = day_mean_interval(gain, combos.dates[confirm])
            rows.append({"決まり": name, "比べる相手": base, "数え方": measure, **{key: round(value, 6) if isinstance(value, float) else value for key, value in row.items()}})
    return pd.DataFrame(rows)


def _ratio_check(combos, q_final: np.ndarray, p_ref: np.ndarray, explore: np.ndarray, confirm: np.ndarray) -> pd.DataFrame:
    hit = combos.payout > 0
    gain = np.full(combos.race_count, np.nan)
    rows_hit = np.flatnonzero(hit & (q_final > 0))
    gain[combos.race_of_row()[rows_hit]] = np.log(p_ref[rows_hit]) - np.log(q_final[rows_hit])
    rows = []
    for title, inside in (("全部", np.ones(combos.race_count, dtype=bool)), ("探す期間", explore), ("確かめる期間", confirm)):
        keep = inside & np.isfinite(gain)
        rows.append({"期間": title, **{key: round(value, 5) if isinstance(value, float) else value for key, value in day_mean_interval(gain[keep], combos.dates[keep]).items()}})
    return pd.DataFrame(rows)


def _race_value(combos, picked: pd.Series, chance: np.ndarray) -> np.ndarray:
    """レースごとの、買った組の「確率 × 届く割合」の合計（買うレースを選ぶ値）。"""
    return np.array([float(chance[rows].sum()) for rows in picked])


def _line(values: np.ndarray, dates: np.ndarray) -> float:
    """1開催日あたり ``RACES_PER_DAY`` レースになる線（値の高いほうから数えて、開催日 × その数 番目の値）。"""
    count = int(round(len(np.unique(dates)) * RACES_PER_DAY))
    return float(np.sort(values)[::-1][min(count, len(values)) - 1])


def _line_table(table: pd.DataFrame, value: np.ndarray, line: float, dates: np.ndarray, explore: np.ndarray, confirm: np.ndarray) -> pd.DataFrame:
    """線以上のレースだけを買ったとき（1日の上限は当てていない。線を超えるレースの数を見るため）。"""
    rows = []
    for title, inside in (("探す期間", explore), ("確かめる期間", confirm)):
        part = table[inside & (value >= line)]
        invested = max(float(part["投資"].sum()), 1.0)
        rows.append({"期間": title, "開催日": len(np.unique(dates[inside])), "線以上のレース": len(part),
                     "帯の見込み（市場・100万円あたり）": round(part["帯の見込み（市場）"].sum() / invested * 1e6, 3),
                     "帯の見込み（比・100万円あたり）": round(part["帯の見込み（比）"].sum() / invested * 1e6, 3),
                     "見込みの回収率（比）": round(part["見込みの払戻（比）"].sum() / invested, 3),
                     "実際の的中": int(part["的中"].sum()), "実際の帯": int(part["帯"].sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
