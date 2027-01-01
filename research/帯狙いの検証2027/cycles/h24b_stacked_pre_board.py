"""入口 H24（通し）: 重ねた点数でレースを選び、発走前の3連単の板で帯の買い目を買ったときの成績を見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h24b_stacked_pre_board.py

先に ``h24_stacked_common.py`` を動かしておく（馬ごとの点数。2026年10月〜12月13日は、重みを固定して当てたもの）。
- 3連単の重み（市場・1〜3着の馬の点数）は、2026年1月〜9月の確定の板で決める。
- レースの点数 = 発走前の板で組んだ帯の買い目（100〜1,000倍の組を、合わせた確率 ÷ 発走前の市場 の高い順に、余裕 1.15 で 1万円まで）の見込みの回収率。
  買い目も点数も、発走前の板と、オッズを使わない点数だけで決まる。確定オッズは精算と見込みの数え直しにだけ使う。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H24-重ねた点数で選んで発走前の板で買う.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import VIRTUAL_MARGIN, obi_stake  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, LATE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.board_buying import normalized, settle_races  # noqa: E402
from 帯狙いの検証2027.cycles.board_pairs import BoardPairs, load_board_pairs  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h14_residual_pre_board import drift_table, summary_table  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import MARGIN, ODDS_RANGE  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import SCORES  # noqa: E402

_FIT_YEAR, _COLUMN = 2026, "e_stack"
#: レースを選ぶ線（点数 = 見込みの回収率）と、点数の高い順に残す割合。
LINES, SHARES = (0.9, 1.0, 1.1, 1.2, 1.3), (0.5, 0.2, 0.1, 0.05)
#: 買い方「残」（H14 で形を決めた: 合わせた確率 ÷ 発走前の市場 が線以上の組を、発走前のオッズの低い順に買う）の線。
RESIDUAL_LINES = (1.2, 1.3)
_FLOOR = 1e-12


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = pd.read_parquet(CACHE / SCORES, columns=["race_id", "no", _COLUMN])
    weights = final_board_weights(scores)
    pairs = load_board_pairs(LATE, CACHE)
    board, logs = attach_scores(as_combos(pairs), scores, [_COLUMN])
    rows = np.repeat(np.isin(pairs.rids, board.rids), np.diff(pairs.starts))
    final = pairs.final[rows].astype(np.float64)
    q_final = normalized(pairs.q_final[rows], board.starts)
    odds, q10 = board.odds.astype(np.float64), board.q.astype(np.float64)
    score = logs[_COLUMN] @ weights[1:]
    p_pre = normalized(np.exp(weights[0] * np.log(q10) + score), board.starts)
    p_ref = normalized(np.exp(weights[0] * np.log(np.maximum(q_final, _FLOOR)) + score), board.starts)
    tilt, stake = p_pre / q10, obi_stake(odds, MARGIN)
    inside = (odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1])
    measures = {"市場": q_final, "倍率": p_ref}
    everything = np.ones(len(odds), dtype=bool)
    full = settle_races(board, final, tilt, stake, inside, measures)
    race_score = _race_score(full, p_pre, odds, stake)
    of_row = board.race_of_row()
    stake25 = obi_stake(odds, VIRTUAL_MARGIN)
    rules = {"今の決まり（市・余裕 1.25。全レース）": (q10 / stake25, stake25, everything), "低い順・余裕 1.15（H05。全レース）": (-odds, stake, everything),
             "重ねた点数の高い組（全レース）": (tilt, stake, inside)}
    rules.update({f"残（重ねた点数。線 {line} 以上の組をオッズの低い順）": (-odds, stake, inside & (tilt >= line)) for line in RESIDUAL_LINES})
    rules.update({f"点数 {line} 以上のレースだけ": (tilt, stake, inside & (race_score >= line)[of_row]) for line in LINES})
    rules.update({f"点数の上位 {int(share * 100)}% のレースだけ": (tilt, stake, inside & (race_score >= np.quantile(race_score, 1.0 - share))[of_row]) for share in SHARES})
    settled = {name: settle_races(board, final, rule_score, rule_stake, allowed, measures) for name, (rule_score, rule_stake, allowed) in rules.items()}
    gain = winner_log(board, p_ref) - winner_log(board, q_final)
    text = ["# H24（通し） 重ねた点数でレースを選び、発走前の板で帯の買い目を買う", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {board.race_count}（{board.dates.min()}〜{board.dates.max()}。開催日 {len(np.unique(board.dates))}）。"
            f"3連単の重み（市場・1着・2着・3着。{_FIT_YEAR}年1〜9月の確定の板で決めた）: {[round(float(value), 2) for value in weights]}", "",
            "## 1. 点数（発走前に分かる見込みの回収率）の散らばり", "", pd.Series(race_score).describe(percentiles=[0.5, 0.8, 0.9, 0.95, 0.99]).round(3).to_frame("点数").T.to_markdown(index=False), "",
            "## 2. 買い方ごとの成績（発走前の板で買って確定の払戻で精算。「倍率」の見込みは、確定の市場 × 重ねた点数 の確率で数えたもの）", "", summary_table(settled).to_markdown(index=False), "",
            "## 3. 買った組の「確定オッズ ÷ 発走前のオッズ」の、同じレースの 100〜1,000倍の全部の組との差", "", drift_table(board, final, q_final, settled).to_markdown(index=False), "",
            "## 4. 重ねた点数の効き目（確定の市場 × 重ねた点数 の、当たった組の対数の確率の、確定の市場そのままとの差。点数で選んだレースごと）", "",
            pd.DataFrame(_gain_rows(gain, race_score, board.dates)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H24-重ねた点数で選んで発走前の板で買う.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def final_board_weights(scores: pd.DataFrame) -> np.ndarray:
    """確定の板（``_FIT_YEAR`` 年。9月まで）で決めた、3連単の重み（市場・1着・2着・3着の馬の点数）。"""
    fit, logs = attach_scores(ComboYearCache(COMBOS, CACHE).load(_FIT_YEAR), scores, [_COLUMN])
    return ConditionalLogit().fit(np.column_stack([np.log(fit.q.astype(np.float64)), logs[_COLUMN]]), fit.payout > 0, fit.starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))


def as_combos(pairs: BoardPairs) -> ComboYear:
    """発走前の板を、組の表の形に直す（``odds`` と ``q`` は発走前のもの。使わない列は 0）。"""
    odds = pairs.odds10.astype(np.float64)
    market = normalized(np.where(odds > 0, 1.0 / np.maximum(odds, _FLOOR), 0.0), pairs.starts)
    blank = np.zeros((len(odds), 3), dtype=np.uint8)
    return ComboYear(int(str(pairs.dates.max())[:4]), pairs.rids, pairs.starts, pairs.dates, pairs.odds10, pairs.payout, market, np.ones(len(odds), dtype=np.float32),
                     np.zeros(len(odds), dtype=np.float32), pairs.h, blank, blank)


def _race_score(settled: pd.DataFrame, p_pre: np.ndarray, odds: np.ndarray, stake: np.ndarray) -> np.ndarray:
    """レースごとの点数 = 帯の買い目の、発走前の確率と発走前のオッズで数えた見込みの回収率（買える組の無いレースは 0）。"""
    values = np.zeros(len(settled))
    for at, picked in enumerate(settled["picked"]):
        if len(picked):
            values[at] = float((p_pre[picked] * odds[picked] * stake[picked]).sum() / stake[picked].sum())
    return values


def _gain_rows(gain: np.ndarray, race_score: np.ndarray, dates: np.ndarray) -> list[dict[str, object]]:
    rows = []
    known = np.isfinite(gain)
    for name, mask in [("全部", known)] + [(f"点数 {line} 以上", known & (race_score >= line)) for line in LINES]:
        if mask.sum() >= 5:
            rows.append({"レース（選び方）": name, **{key: (value if key == "レース" else round(value, 5)) for key, value in day_mean_interval(gain[mask], dates[mask]).items()}})
    return rows


if __name__ == "__main__":
    main()
