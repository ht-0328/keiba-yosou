"""入口 H60: 発走10分前の全部の券種の板から確定の3連単のオッズを見立て、「帯に届く確率 ÷ 金額」で組と金額を選ぶと、同じ投資で帯に届く見込みが増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h60_reach_staking.py

- 予想は使わない（市場だけ）。金額の置き方の確かめ（``h05_stake_sizing.py`` の続き）。
- 式と外れ方は 2026年10月4日〜11月29日のレースで決め、12月5日〜20日に当てる（H05 と同じ区切り）。
- 比べる相手は、H05 の決め方（板のオッズの低い順・余裕 1.15）。「帯の見込み」の数え方も H05 と同じ。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H60-帯に届く確率で金額を決める.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.obi_rules import RACE_BUDGET_YEN  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_pairs import BoardPairs, load_board_pairs  # noqa: E402
from 帯狙いの検証2027.cycles.combo_pool_gaps import dense_board, pool_gaps  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h05_stake_sizing import CONFIRM_FIRST, EXPLORE_LAST, FIT_RANGE, fill_race, low_first, stake_table  # noqa: E402
from 帯狙いの検証2027.cycles.trifecta_final_forecast import TrifectaFinalForecast  # noqa: E402

_POOLS = ("3連複", "馬単", "馬連", "単勝")
_MARGINS = (1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.35)
BASE, MAIN = "今の決め方（H05。板の低い順・余裕 1.15）", "見立て ＋ 届く確率（登録した形）"
BOARD_ONLY = "板のまま ＋ 届く確率（参考）"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pairs = load_board_pairs(LATE, CACHE)
    race = pairs.race_of_row()
    explore, confirm = pairs.dates <= EXPLORE_LAST, pairs.dates >= CONFIRM_FIRST
    board, final = pairs.odds10.astype(np.float64), pairs.final.astype(np.float64)
    materials = all_materials(pairs, race)
    inside = explore[race] & (board >= FIT_RANGE[0]) & (board < FIT_RANGE[1])
    formula = TrifectaFinalForecast.fit(materials, board, final, pairs.q_final, inside)
    plain = TrifectaFinalForecast.fit(materials, board, final, pairs.q_final, inside, use_formula=False)
    forecast = formula.odds(materials, board)
    by_margin = {margin: stake_table(pairs, lambda at, margin=margin: low_first(pairs, at, forecast, margin)) for margin in _MARGINS}
    best = max(_MARGINS, key=lambda margin: by_margin[margin]["帯の見込み"][explore].mean())
    tables = {BASE: stake_table(pairs, lambda at: low_first(pairs, at, board, 1.15)), MAIN: reach_table(pairs, formula, forecast),
              f"見立ての低い順・余裕 {best}": by_margin[best], BOARD_ONLY: reach_table(pairs, plain, board)}
    names = ["定数", "log 3連単の板", *[f"{name}の板との差" for name in _POOLS], "log 頭数"]
    text = ["# H60 帯に届く確率で、組と金額を決める（3連単・市場だけ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {pairs.race_count}（式を決めた {int(explore.sum())}・当てた {int(confirm.sum())}）。", "",
            "## 主な指標: 当てた期間の、1レースの帯の見込みの差（今の決め方との差）", "", pd.DataFrame(differences(pairs, tables, confirm)).to_markdown(index=False), "",
            "## 期間ごとの成績（1レース 1万円まで。全レースを買ったとして）", "", pd.DataFrame(summary(tables, explore, confirm)).to_markdown(index=False), "",
            "## 見立ての式の重み", "", pd.DataFrame({"材料": names, "重み": np.round(formula.weights, 4)}).to_markdown(index=False), "",
            "## 見立ての近さ（|log(確定 ÷ 見立て)|。確定の市場の確率で重み付け。板のオッズ 50〜10,000倍）", "", pd.DataFrame(closeness(pairs, race, {"板のまま": board, "見立て": forecast}, explore, confirm)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H60-帯に届く確率で金額を決める.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def all_materials(pairs: BoardPairs, race: np.ndarray) -> np.ndarray:
    """見立ての式の材料（行, 7）: 1・log 3連単の板・ほかの4つの券種の板との差・log 頭数。ほかの板に無い組の差は 0 とする（何も足さない）。"""
    inverse = 1.0 / pairs.odds10.astype(np.float64)
    market = inverse / np.add.reduceat(inverse, pairs.starts[:-1])[race]
    gaps = pool_gaps(race, pairs.h, market, early_boards(pairs.rids), pairs.race_count)
    field = np.isfinite(pairs.win10).sum(axis=1)[race]
    return np.column_stack([np.ones(len(race)), np.log(pairs.odds10.astype(np.float64)), *[np.nan_to_num(gaps[name]) for name in _POOLS], np.log(np.maximum(field, 3))])


def early_boards(rids: np.ndarray) -> dict[str, np.ndarray]:
    """券種の名前 → 発走10分前の市場の確率（``rids`` の並びのレース。番地で引ける形）。"""
    early = pd.read_pickle(LATE / "10分前.pkl")
    early = early[(early["odds"] > 0) & early["kind"].isin(_POOLS)]
    early = early.assign(at=pd.Series(np.arange(len(rids)), index=rids).reindex(early["rid"].astype(np.int64)).to_numpy())
    early = early[early["at"].notna()].drop_duplicates(["at", "kind", "combo"])
    boards = {}
    for kind, part in early.groupby("kind"):
        at, inverse = part["at"].to_numpy(dtype=np.int64), 1.0 / part["odds"].to_numpy(dtype=np.float64)
        share = inverse / np.bincount(at, weights=inverse, minlength=len(rids))[at]
        boards[kind] = dense_board(at, _numbers(part["combo"].to_numpy(dtype=np.int64), kind), share, len(rids), ordered=kind in ("馬単", "単勝"))
    return boards


def _numbers(combo: np.ndarray, kind: str) -> np.ndarray:
    """組の番号（馬番を2桁ずつ並べた整数）を、馬番の並びに分ける。"""
    if kind == "単勝":
        return combo[:, None]
    if kind == "3連複":
        return np.column_stack([combo // 10000, combo // 100 % 100, combo % 100])
    return np.column_stack([combo // 100, combo % 100])


def reach_table(pairs: BoardPairs, model: TrifectaFinalForecast, forecast: np.ndarray) -> pd.DataFrame:
    """「市場の確率 × 届く確率 ÷ 金額」の高い組から、1レース 1万円まで積んだときの、レースごとの表。"""
    stake, ratio = model.best_stake(forecast)
    inverse = 1.0 / forecast
    chance = inverse / np.add.reduceat(inverse, pairs.starts[:-1])[pairs.race_of_row()]

    def rule(at: int) -> tuple[np.ndarray, np.ndarray]:
        part = slice(int(pairs.starts[at]), int(pairs.starts[at + 1]))
        value = (chance * ratio)[part]
        candidates = np.flatnonzero((stake[part] <= RACE_BUDGET_YEN) & (value > 0))
        return fill_race(candidates[np.argsort(-value[candidates], kind="stable")], stake[part], part.start)

    return stake_table(pairs, rule)


def differences(pairs: BoardPairs, tables: dict[str, pd.DataFrame], confirm: np.ndarray) -> list[dict[str, object]]:
    base = tables[BASE]["帯の見込み"]
    rows = []
    for name in [name for name in tables if name != BASE]:
        gain = day_mean_interval((tables[name]["帯の見込み"] - base).to_numpy()[confirm], pairs.dates[confirm])
        rows.append({"決め方": name, "レース": gain["レース"], "差": round(gain["平均"], 6), "90%の幅（下）": round(gain["90%の幅（下）"], 6), "90%の幅（上）": round(gain["90%の幅（上）"], 6),
                     "片側のp": round(gain["片側のp"], 5), "今の決め方の値": round(float(base[confirm].mean()), 6)})
    return rows


def summary(tables: dict[str, pd.DataFrame], explore: np.ndarray, confirm: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for title, chosen in (("当てた期間", confirm), ("式を決めた期間", explore)):
        for name, table in tables.items():
            part = table[chosen]
            rows.append({"期間": title, "決め方": name, "レース": len(part), "1レースの投資": round(part["投資"].mean()), "1レースの組": round(part["組"].mean(), 1),
                         "帯の見込み（100万円あたり）": round(part["帯の見込み"].sum() / part["投資"].sum() * 1e6, 4), "当たった組が帯に届く見込み": round(part["帯の見込み"].sum() / part["当たる見込み"].sum(), 3),
                         "市場の見込みの回収率": round(part["市場の見込みの払戻"].sum() / part["投資"].sum(), 3), "実際の的中": int(part["的中"].sum()), "実際の帯": int(part["帯"].sum())})
    return rows


def closeness(pairs: BoardPairs, race: np.ndarray, forecasts: dict[str, np.ndarray], explore: np.ndarray, confirm: np.ndarray) -> list[dict[str, object]]:
    board, final = pairs.odds10.astype(np.float64), pairs.final.astype(np.float64)
    inside = (board >= FIT_RANGE[0]) & (board < FIT_RANGE[1])
    return [{"期間": title, "見立て": name, "対数の差の大きさ": round(float(np.average(np.abs(np.log(final[rows] / odds[rows])), weights=pairs.q_final[rows])), 4),
             "対数の差の平均": round(float(np.average(np.log(final[rows] / odds[rows]), weights=pairs.q_final[rows])), 4)}
            for title, chosen in (("当てた期間", confirm), ("式を決めた期間", explore)) for rows in [inside & chosen[race]] for name, odds in forecasts.items()]


if __name__ == "__main__":
    main()
