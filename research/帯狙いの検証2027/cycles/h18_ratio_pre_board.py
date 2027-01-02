"""入口 H18: 倍率（H13）と発走前の予想の1着の比で選んだ組を、発走前の板で買う通しの確かめ（動きは使わない）。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h18_ratio_pre_board.py

- 3連単の重み（市場・3頭の倍率・3頭の比）を 2025年9月〜2026年9月の確定の板で決め、2026年10月4日〜12月13日に当てる。
- 買い方: 合わせた確率 ÷ 発走前の市場 が線以上・1,000倍未満の組を、発走前のオッズの低い順に、余裕 1.15 で 1万円まで（H14 と同じ）。
先に ``h13_residual_common.py`` を動かしておく。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H18-倍率と比で選んで発走前の板で買う.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import RACES_PER_DAY, VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import normalized, settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.board_pairs import load_board_pairs  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import between, take_races, winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.h14_residual_pre_board import MARGIN, MAX_ODDS, drift_table, summary_table  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

_FIT, _TEST = ("2025-09-01", "2026-09-30"), ("2026-10-04", "2026-12-13")
_EXPLORE_LAST = np.datetime64("2026-11-29")
_RATIO_BOUNDS = (0.2, 5.0)
#: 線の候補（形ごと）。倍率だけの形は H14 で選んだ線。
LINES, RESIDUAL_LINE = (1.2, 1.3, 1.4, 1.5), 1.3
_MAX_NO, _FLOOR = 18, 1e-12
_SPECS = {"倍率だけ": ("倍率",), "倍率＋発走前の比": ("倍率", "比")}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    folder = REPORTS / "発走前のオッズで学び直す"
    decision = DecisionLoader(RelearnedModelHorses(folder / "印の成績の予測", LATE, HORSES, folder), LATE, CACHE).load()
    tables = _horse_tables(decision)
    combos = decision.combos
    complete = _complete(combos, tables)
    fit_races, test_races = _inside(combos, complete, _FIT), _inside(combos, complete, _TEST)
    fit, test = take_races(combos, fit_races), take_races(combos, test_races)
    weights, rows = {}, []
    for name, parts in _SPECS.items():
        weights[name] = ConditionalLogit().fit(_features(fit, tables, fit_races, parts), fit.payout > 0, fit.starts[:-1], np.append(1.0, np.ones(3 * len(parts))))
        probability = ConditionalLogit.probability(_features(test, tables, test_races, parts), weights[name], test.starts[:-1])
        gain = winner_log(test, probability) - winner_log(test, test.q.astype(np.float64))
        known = np.isfinite(gain)
        rows.append({"形": name, **_rounded(day_mean_interval(gain[known], test.dates[known])), "決めた重み": str([round(float(value), 2) for value in weights[name]])})
    board, final, q_final, scores = _pre_board(decision, tables, complete, weights)
    odds, q10 = board.odds.astype(np.float64), board.q.astype(np.float64)
    stake15, stake25, everything = obi_stake(odds, MARGIN), obi_stake(odds, VIRTUAL_MARGIN), np.ones(len(odds), dtype=bool)
    tilt = {name: normalized(np.exp(weights[name][0] * np.log(q10) + scores[name]), board.starts) / q10 for name in _SPECS}
    p_ref = normalized(np.where(q_final > 0, np.exp(weights["倍率＋発走前の比"][0] * np.log(np.maximum(q_final, _FLOOR)) + scores["倍率＋発走前の比"]), 0.0), board.starts)
    rules = {"今の決まり（市・余裕 1.25）": (q10 / stake25, stake25, everything), "低い順・余裕 1.15（H05）": (-odds, stake15, everything),
             f"残（倍率だけ。線 {RESIDUAL_LINE}）": (-odds, stake15, (tilt["倍率だけ"] >= RESIDUAL_LINE) & (odds < MAX_ODDS))}
    rules.update({f"残2（倍率＋比。線 {line}）": (-odds, stake15, (tilt["倍率＋発走前の比"] >= line) & (odds < MAX_ODDS)) for line in LINES})
    settled = {name: settle_races(board, final, score, stake, allowed, {"市場": q_final, "倍率": p_ref}) for name, (score, stake, allowed) in rules.items()}
    explore = board.dates <= _EXPLORE_LAST
    days = len(np.unique(board.dates[explore]))
    counts = pd.DataFrame([{"線": line, "開催日": days, "買える組のあるレース": int((settled[f"残2（倍率＋比。線 {line}）"]["投資"][explore] > 0).sum())} for line in LINES])
    counts["1開催日あたり"] = (counts["買える組のあるレース"] / days).round(2)
    chosen = float(counts.loc[(counts["1開催日あたり"] - RACES_PER_DAY).abs().idxmin(), "線"])
    text = ["# H18 倍率（H13）と発走前の予想の比で選んだ組を、発走前の板で買う（通しの確かめ）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"重みを決める: {fit.race_count} レース（{_FIT[0]}〜{_FIT[1]}）。当てる: {test.race_count} レース（{_TEST[0]}〜{_TEST[1]}）。発走前の板のあるレース: {board.race_count}。", "",
            "## 1. 当たった組の対数の確率の、確定の市場そのままとの差（当てる期間。確定の板）", "", pd.DataFrame(rows).to_markdown(index=False), "",
            "## 2. 線ごとの、買える組のあるレースの数（探す期間。これで線を選んだ）", "", counts.to_markdown(index=False), "", f"選んだ線: {chosen}", "",
            "## 3. 買い方ごとの成績（発走前の板で買って、確定の払戻で精算。「倍率」の見込みは、確定の市場 × 倍率 × 比 の確率で数えたもの）", "", summary_table(settled).to_markdown(index=False), "",
            "## 4. 買った組の「確定オッズ ÷ 発走前のオッズ」の、同じレースの 100〜1,000倍の全部の組との差", "", drift_table(board, final, q_final, settled).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H18-倍率と比で選んで発走前の板で買う.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _horse_tables(decision) -> dict[str, np.ndarray]:
    """（レースの数, 19）の表: H13 の倍率の対数と、発走前の予想の1着の比の対数。"""
    combos = decision.combos
    multipliers = pd.read_parquet(CACHE / "H13-市場の残りの倍率.parquet", columns=["race_id", "no", "g_win"])
    race_of = pd.Series(np.arange(combos.race_count), index=combos.rids.astype(str))
    known = multipliers[multipliers["race_id"].isin(race_of.index)]
    residual = np.full((combos.race_count, _MAX_NO + 1), np.nan)
    residual[race_of.reindex(known["race_id"]).to_numpy(), known["no"].to_numpy()] = known["g_win"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(np.clip(decision.horse["model_win"] / decision.horse["market_win"], *_RATIO_BOUNDS))
    return {"倍率": residual, "比": ratio}


def _complete(combos: ComboYear, tables: dict[str, np.ndarray]) -> np.ndarray:
    """1〜3着に置いた馬の全部で、倍率と比がそろうレース（真偽）。"""
    rows_race, numbers = combos.race_of_row()[:, None], combos.h.astype(np.int64)
    return np.logical_and.reduceat(np.all([np.isfinite(table[rows_race, numbers]).all(axis=1) for table in tables.values()], axis=0), combos.starts[:-1])


def _inside(combos: ComboYear, complete: np.ndarray, period: tuple[str, str]) -> np.ndarray:
    races = between(combos, *period)
    return races[complete[races]]


def _features(part: ComboYear, tables: dict[str, np.ndarray], races: np.ndarray, parts: tuple[str, ...]) -> np.ndarray:
    """``part``（もとの表から ``races`` を取り出したもの）の材料: 市場の対数と、形の材料ごとに 1〜3着の馬の値。"""
    rows_race, numbers = races[part.race_of_row()][:, None], part.h.astype(np.int64)
    return np.column_stack([np.log(part.q.astype(np.float64))] + [tables[name][rows_race, numbers] for name in parts])


def _pre_board(decision, tables: dict[str, np.ndarray], complete: np.ndarray, weights: dict[str, np.ndarray]):
    """発走前の板のあるレース（当てる期間・材料のそろうもの）の、板の組の表（``odds`` は発走前）・確定オッズ・確定の市場の確率・形ごとの点数。"""
    pairs = load_board_pairs(LATE, CACHE)
    race_of = pd.Series(np.arange(decision.combos.race_count), index=decision.combos.rids)
    at = race_of.reindex(pairs.rids).to_numpy()
    usable = np.isfinite(at) & (pairs.dates >= np.datetime64(_TEST[0])) & (pairs.dates <= np.datetime64(_TEST[1]))
    usable[usable] = complete[at[usable].astype(int)]
    sizes = np.diff(pairs.starts)
    rows = np.repeat(usable, sizes)
    kept_sizes = sizes[usable]
    starts = np.append(0, np.cumsum(kept_sizes)).astype(np.int64)
    odds, numbers = pairs.odds10[rows].astype(np.float64), pairs.h[rows].astype(np.int64)
    q10 = normalized(1.0 / odds, starts)
    rows_race = np.repeat(at[usable].astype(int), kept_sizes)[:, None]
    scores = {name: np.column_stack([tables[part][rows_race, numbers] for part in parts]) @ weights[name][1:] for name, parts in _SPECS.items()}
    shape = np.zeros((len(odds), 3), dtype=np.uint8)
    board = ComboYear(2026, pairs.rids[usable], starts, pairs.dates[usable], odds, pairs.payout[rows], q10, np.ones(len(odds)), np.zeros(len(odds)),
                      pairs.h[rows], shape, shape)
    return board, pairs.final[rows].astype(np.float64), pairs.q_final[rows].astype(np.float64), scores


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
