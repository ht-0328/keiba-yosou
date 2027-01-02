"""入口 H33: 系統が5つとも上を向いた馬を1着に置いた3連単の組は、同じ割安の線を超えたほかの組より回収率が高いかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h33_axis_first.py

先に ``h24_stacked_common.py`` を動かしておく（系統ごとの倍率と重ねた点数）。
- 軸の馬 = 市場より上を向いた系統が5つ・重ねた確率 ÷ 単勝の市場 が 1.1 以上の馬。
- 対象は、合わせた確率 ÷ 3連単の市場 が 1.2 以上・100〜1,000倍の組（H26 と同じ）。軸の馬を1着に置いた組と、そうでない組に分ける。
- 確定の板（探す 2022〜2024年・確かめる 2025年1月〜2026年9月）と、発走前の板（2026年10月4日〜12月13日。参考）で数える。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H33-一致した馬を1着の軸に.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import normalized, settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.board_pairs import load_board_pairs  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_ratio_gap_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import MARGIN, ODDS_RANGE, VALUE_LINE, YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h24b_stacked_pre_board import as_combos, final_board_weights  # noqa: E402
from 帯狙いの検証2027.cycles.h26_agreement_combos import bought_summary, count_rows, group_rows  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import PERIODS, stacked_horses  # noqa: E402

_SCORE, _AXIS = "e_stack", "axis"
#: 軸の馬の線（重ねた確率 ÷ 単勝の市場）。
AXIS_LINE = 1.1
_FLOOR = 1e-12
_NAMES = {1: "軸の馬を1着に置いた組", 0: "そうでない組"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = axis_scores()
    cache = ComboYearCache(COMBOS, CACHE)
    groups, bought = [], []
    previous = None
    for year in YEARS:
        combos, logs = attach_scores(cache.load(year), scores, [_SCORE, _AXIS])
        if previous is not None:
            weights = ConditionalLogit().fit(np.column_stack([np.log(previous[0].q.astype(np.float64)), previous[1][_SCORE]]), previous[0].payout > 0,
                                             previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            market, odds = combos.q.astype(np.float64), combos.odds.astype(np.float64)
            probability = ConditionalLogit.probability(np.column_stack([np.log(market), logs[_SCORE]]), weights, combos.starts[:-1])
            first = logs[_AXIS][:, 0]
            groups.append(group_rows(combos, probability, probability / market, odds, first))
            bought.append(axis_bought(combos, odds, probability, market, probability / market, odds, first > 0.5))
        previous = (combos, logs)
    groups, bought = pd.concat(groups, ignore_index=True), pd.concat(bought, ignore_index=True)
    text = ["# H33 系統が5つとも上を向いた馬を、3連単の1着の軸に置く", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"軸の馬 = 上を向いた系統が {len(FAMILIES)}つ・重ねた確率 ÷ 単勝の市場 {AXIS_LINE} 以上。対象の組 = 合わせた確率 ÷ 市場 {VALUE_LINE} 以上・{int(ODDS_RANGE[0])}〜{int(ODDS_RANGE[1])}倍。", ""]
    for name in ("探す", "確かめる"):
        first, last = (pd.Timestamp(value) for value in PERIODS[name])
        text += report(f"確定の板・期間: {name}", groups[(groups["day"] >= first) & (groups["day"] <= last)], bought[(bought["day"] >= first) & (bought["day"] <= last)])
    text += report("発走前の板（2026年10月4日〜12月13日。参考。買い目は発走前の板だけで決め、確定の払戻で精算）", *pre_board(scores))
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H33-一致した馬を1着の軸に.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def axis_scores() -> pd.DataFrame:
    """馬ごとの、重ねた点数（e_stack）と、軸の馬かどうか（1 か 0）。"""
    horses = stacked_horses()
    horses = horses[horses["p"].notna()]
    axis = (horses["above"] >= len(FAMILIES)) & (horses["ratio"] >= AXIS_LINE)
    return pd.DataFrame({"race_id": horses["race_id"].astype(str), "no": horses["no"], _SCORE: horses["e"], _AXIS: axis.astype(float)})


def axis_bought(combos: ComboYear, final: np.ndarray, measure: np.ndarray, market: np.ndarray, tilt: np.ndarray, odds: np.ndarray, axis: np.ndarray) -> pd.DataFrame:
    """選び方ごとに、対象の組を 合わせた確率 ÷ 市場 の高い順に、帯に要る金額で 1万円まで買ったときの、レースごとの成績。"""
    band = (odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1]) & (tilt >= VALUE_LINE)
    stake = obi_stake(odds, MARGIN)
    parts = []
    for name, allowed in (("対象の組の全部", band), (_NAMES[1] + "だけ", band & axis), (_NAMES[0] + "だけ", band & ~axis)):
        settled = settle_races(combos, final, tilt, stake, allowed, {"合": measure, "市": market})
        parts.append(settled.drop(columns=["picked"]).assign(選び方=name, day=combos.dates))
    return pd.concat(parts, ignore_index=True)


def pre_board(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """発走前の板での、同じ2つの表。組を選ぶのは発走前の板と点数だけ。見込みは、確定の市場 × 点数 の確率で数える。"""
    weights = final_board_weights(scores[["race_id", "no", _SCORE]])
    pairs = load_board_pairs(LATE, CACHE)
    board, logs = attach_scores(as_combos(pairs), scores, [_SCORE, _AXIS])
    rows = np.repeat(np.isin(pairs.rids, board.rids), np.diff(pairs.starts))
    final, q_final = pairs.final[rows].astype(np.float64), normalized(pairs.q_final[rows], board.starts)
    odds, q10 = board.odds.astype(np.float64), board.q.astype(np.float64)
    score = logs[_SCORE] @ weights[1:]
    tilt = normalized(np.exp(weights[0] * np.log(q10) + score), board.starts) / q10
    p_ref = normalized(np.exp(weights[0] * np.log(np.maximum(q_final, _FLOOR)) + score), board.starts)
    first = logs[_AXIS][:, 0]
    return group_rows(board, p_ref, tilt, odds, first), axis_bought(board, final, p_ref, q_final, tilt, odds, first > 0.5)


def report(title: str, groups: pd.DataFrame, bought: pd.DataFrame) -> list[str]:
    axis, other = groups[groups["一致の数"] == 1].groupby("day").sum(), groups[groups["一致の数"] == 0].groupby("day").sum()
    days = axis.index.union(other.index)
    axis, other = axis.reindex(days, fill_value=0.0), other.reindex(days, fill_value=0.0)
    gap = day_ratio_gap_interval(axis["払戻"].to_numpy(), axis["組"].to_numpy() * 100.0, other["払戻"].to_numpy(), other["組"].to_numpy() * 100.0, days.to_numpy())
    counts = pd.DataFrame(count_rows(groups))
    counts["一致の数"] = counts["一致の数"].map(_NAMES)
    return [f"## {title}", "", f"### 主な指標: {_NAMES[1]}の回収率 − {_NAMES[0]}の回収率（100円ずつ）", "",
            pd.DataFrame([{key: round(value, 4) for key, value in gap.items()}]).to_markdown(index=False), "",
            "### 組の分け方ごと（100円ずつ買ったとき）", "", counts.rename(columns={"一致の数": "組の分け方"}).to_markdown(index=False), "",
            "### 帯の買い目（選び方ごと。買える組のあるレースを 1万円まで）", "", pd.DataFrame(bought_summary(bought)).to_markdown(index=False), ""]


if __name__ == "__main__":
    main()
