"""入口 H26: 3連単の組を、見込みの高さではなく「別々の系統のモデルの一致」で選ぶと、実際の回収率が上がるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h26_agreement_combos.py

先に ``h24_stacked_common.py`` を動かしておく（混ざりの無い材料の、系統ごとの倍率と重ねた点数）。
- 馬ごとに「市場より上を向いた系統の数」（0〜5）を数え、組の 1〜3着に置いた3頭の最小値を、組の一致の数とする。
- 対象は、合わせた確率 ÷ 市場 が 1.2 以上・100〜1,000倍の組。確定の板（2022年〜2026年9月）と、発走前の板（2026年10月4日〜12月13日）の両方で数える。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H26-一致で組を選ぶ.md``。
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
from 帯狙いの検証2027.cycles.day_bootstrap import day_ratio_gap_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import MARGIN, ODDS_RANGE, VALUE_LINE, YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import MULTIPLIERS, SCORES  # noqa: E402
from 帯狙いの検証2027.cycles.h24b_stacked_pre_board import as_combos, final_board_weights  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402

_SCORE, _ABOVE = "e_stack", "above"
#: 一致の数がこの値以上の組を「一致した組」と呼ぶ（主な指標で、これ未満の組と比べる）。
AGREE_LINE = 4
_FLOOR = 1e-12


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = horse_scores()
    cache = ComboYearCache(COMBOS, CACHE)
    groups, bought = [], []
    previous = None
    for year in YEARS:
        combos, logs = attach_scores(cache.load(year), scores, [_SCORE, _ABOVE])
        if previous is not None:
            weights = ConditionalLogit().fit(np.column_stack([np.log(previous[0].q.astype(np.float64)), previous[1][_SCORE]]), previous[0].payout > 0,
                                             previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            probability = ConditionalLogit.probability(np.column_stack([np.log(combos.q.astype(np.float64)), logs[_SCORE]]), weights, combos.starts[:-1])
            odds = combos.odds.astype(np.float64)
            agree = logs[_ABOVE].min(axis=1)
            groups.append(group_rows(combos, probability, probability / combos.q.astype(np.float64), odds, agree))
            bought.append(bought_rows(combos, odds, probability, combos.q.astype(np.float64), probability / combos.q.astype(np.float64), odds, agree))
            print(year, [round(float(value), 2) for value in weights], flush=True)
        previous = (combos, logs)
    text = ["# H26 3連単の組を「別々の系統のモデルの一致」で選ぶ", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"対象: 合わせた確率 ÷ 市場 が {VALUE_LINE} 以上・{int(ODDS_RANGE[0])}〜{int(ODDS_RANGE[1])}倍の組。一致の数 = 3頭の「市場より上を向いた系統の数」の最小値。", ""]
    text += _report("確定の板（2022年〜2026年9月。診断）", pd.concat(groups, ignore_index=True), pd.concat(bought, ignore_index=True))
    text += _report("発走前の板（2026年10月4日〜12月13日。買い目は発走前の板だけで決め、確定の払戻で精算）", *_pre_board(scores))
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H26-一致で組を選ぶ.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def horse_scores() -> pd.DataFrame:
    """馬ごとの、重ねた点数と、市場より上を向いた系統の数。"""
    multipliers = pd.read_parquet(CACHE / MULTIPLIERS, columns=["race_id", "no", *[f"g_{family}" for family in FAMILIES]])
    multipliers[_ABOVE] = (multipliers[[f"g_{family}" for family in FAMILIES]].to_numpy() > 0).sum(axis=1).astype(float)
    return pd.read_parquet(CACHE / SCORES, columns=["race_id", "no", _SCORE]).merge(multipliers[["race_id", "no", _ABOVE]], on=["race_id", "no"], how="inner")


def group_rows(combos: ComboYear, probability: np.ndarray, tilt: np.ndarray, odds: np.ndarray, agree: np.ndarray) -> pd.DataFrame:
    """開催日 × 一致の数ごとの、対象の組の数・見込みの的中・的中・払戻（100円ずつ）。``odds`` は買うときのオッズ、``probability`` は見込みを数える確率。"""
    band = (odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1]) & (tilt >= VALUE_LINE)
    frame = pd.DataFrame({"day": combos.dates[combos.race_of_row()][band], "一致の数": agree[band].astype(int), "組": 1.0, "見込み": probability[band],
                          "的中": (combos.payout[band] > 0).astype(float), "払戻": combos.payout[band].astype(np.float64)})
    return frame.groupby(["day", "一致の数"], as_index=False).sum()


def bought_rows(combos: ComboYear, final: np.ndarray, measure: np.ndarray, market: np.ndarray, tilt: np.ndarray, odds: np.ndarray, agree: np.ndarray) -> pd.DataFrame:
    """選び方ごとに、対象の組を 合わせた確率 ÷ 市場 の高い順に、帯に要る金額で 1万円まで買ったときの、レースごとの成績。"""
    band = (odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1]) & (tilt >= VALUE_LINE)
    stake = obi_stake(odds, MARGIN)
    parts = []
    for name, allowed in (("対象の組の全部", band), (f"一致の数 {AGREE_LINE} 以上", band & (agree >= AGREE_LINE)), ("一致の数 5", band & (agree >= len(FAMILIES)))):
        settled = settle_races(combos, final, tilt, stake, allowed, {"合": measure, "市": market})
        parts.append(settled.drop(columns=["picked"]).assign(選び方=name, day=combos.dates))
    return pd.concat(parts, ignore_index=True)


def _pre_board(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """発走前の板での、同じ2つの表。組を選ぶのは発走前の板と点数だけ。見込みは、確定の市場 × 点数 の確率で数える。"""
    weights = final_board_weights(scores[["race_id", "no", _SCORE]])
    pairs = load_board_pairs(LATE, CACHE)
    board, logs = attach_scores(as_combos(pairs), scores, [_SCORE, _ABOVE])
    rows = np.repeat(np.isin(pairs.rids, board.rids), np.diff(pairs.starts))
    final, q_final = pairs.final[rows].astype(np.float64), normalized(pairs.q_final[rows], board.starts)
    odds, q10 = board.odds.astype(np.float64), board.q.astype(np.float64)
    score = logs[_SCORE] @ weights[1:]
    tilt = normalized(np.exp(weights[0] * np.log(q10) + score), board.starts) / q10
    p_ref = normalized(np.exp(weights[0] * np.log(np.maximum(q_final, _FLOOR)) + score), board.starts)
    agree = logs[_ABOVE].min(axis=1)
    return group_rows(board, p_ref, tilt, odds, agree), bought_rows(board, final, p_ref, q_final, tilt, odds, agree)


def _report(title: str, groups: pd.DataFrame, bought: pd.DataFrame) -> list[str]:
    high, low = groups[groups["一致の数"] >= AGREE_LINE].groupby("day").sum(), groups[groups["一致の数"] < AGREE_LINE].groupby("day").sum()
    days = high.index.union(low.index)
    high, low = high.reindex(days, fill_value=0.0), low.reindex(days, fill_value=0.0)
    gap = day_ratio_gap_interval(high["払戻"].to_numpy(), high["組"].to_numpy() * 100.0, low["払戻"].to_numpy(), low["組"].to_numpy() * 100.0, days.to_numpy())
    return [f"## {title}", "", f"### 主な指標: 一致の数 {AGREE_LINE} 以上の組の回収率 − {AGREE_LINE} 未満の組の回収率", "",
            pd.DataFrame([{key: round(value, 4) for key, value in gap.items()}]).to_markdown(index=False), "",
            "### 一致の数ごと（100円ずつ買ったとき）", "", pd.DataFrame(_count_rows(groups)).to_markdown(index=False), "",
            "### 帯の買い目（選び方ごと。買える組のあるレースを 1万円まで）", "", pd.DataFrame(_bought_summary(bought)).to_markdown(index=False), ""]


def _count_rows(groups: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for count, part in groups.groupby("一致の数"):
        interval = day_ratio_interval(part["払戻"].to_numpy(), part["組"].to_numpy() * 100.0, part["day"].to_numpy())
        rows.append({"一致の数": int(count), "組": int(part["組"].sum()), "見込みの的中": round(float(part["見込み"].sum()), 1), "的中": int(part["的中"].sum()),
                     "的中 ÷ 見込み": round(float(part["的中"].sum() / max(part["見込み"].sum(), _FLOOR)), 3), "回収率": round(interval["比"], 3),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _bought_summary(bought: pd.DataFrame) -> list[dict[str, object]]:
    span = max((bought["day"].max() - bought["day"].min()) / np.timedelta64(1, "D") / 365.25, 1e-9)
    rows = []
    for name, part in bought.groupby("選び方", sort=False):
        part = part[part["投資"] > 0]
        invested = max(float(part["投資"].sum()), 1.0)
        interval = day_ratio_interval(part["払戻"].to_numpy(), part["投資"].to_numpy(), part["day"].to_numpy()) if len(part) else {"比": 0.0, "90%の幅（下）": 0.0, "90%の幅（上）": 0.0}
        rows.append({"選び方": name, "買ったレース": len(part), "1年あたり": round(len(part) / span, 1), "1レースの投資": round(invested / max(len(part), 1)),
                     "見込みの回収率": round(float(part["見込みの払戻（合）"].sum()) / invested, 3), "同（市場の数え方）": round(float(part["見込みの払戻（市）"].sum()) / invested, 3),
                     "帯の見込み": round(float(part["帯の見込み（合）"].sum()), 2), "見込みの的中": round(float(part["当たる見込み（合）"].sum()), 1), "的中": int(part["的中"].sum()), "帯": int(part["帯"].sum()),
                     "実際の回収率": round(interval["比"], 3), "90%の幅（下）": round(interval["90%の幅（下）"], 2), "90%の幅（上）": round(interval["90%の幅（上）"], 2)})
    return rows


if __name__ == "__main__":
    main()
