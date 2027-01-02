"""入口 H25: 組の点数の高いところの見込みを縮める直し（較正）をして、絞った段でも見込みと実際が合うかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h25_tail_calibration.py

先に ``h24_stacked_common.py`` を動かしておく（混ざりの無い材料で学んだ系統のモデルを重ねた点数）。作りは H23 と同じで、次の1つだけ足す。
直す前の表も出す（H23 の数え直し。H23 の「5つを重ねる形」は、展開の予想の列を通じて確定オッズを間接的に含んでいた）。
- 組の点数 s（3頭の点数に重みを掛けた合計）が線 s0 を超えた分 max(s − s0, 0) を材料に足して、重みを決め直す。
  s0 は、前の年の 100〜1,000倍の組の s の上から 10% の値。重みも前の年の確定の板で決める。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H25-高いところの見込みを縮める.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import CLEAN_FORM, ODDS_RANGE, YEARS, main_row, race_rows, tier_summary  # noqa: E402

_FORM, _FILE, _COLUMN = CLEAN_FORM
#: 線 s0 を決める割合（前の年の 100〜1,000倍の組の点数の、上からこの割合の値）。
_TOP_SHARE = 0.1


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    column = _COLUMN
    scores = pd.read_parquet(CACHE / _FILE, columns=["race_id", "no", column])
    cache = ComboYearCache(COMBOS, CACHE)
    tables, plains, gains, days, notes = [], [], [], [], []
    previous = None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, [column])
        if previous is not None:
            base, line, fixed = fit_with_tail(previous[0], previous[1][column])
            plain, shrunk = apply_with_tail(current[0], current[1][column], base, line, fixed)
            gain = winner_log(current[0], shrunk) - winner_log(current[0], plain)
            gains.append(gain[np.isfinite(gain)])
            days.append(current[0].dates[np.isfinite(gain)])
            tables.append(race_rows(current[0], shrunk))
            plains.append(race_rows(current[0], plain))
            notes.append({"当てる年": year, "直す前の重み（市場・1着・2着・3着）": str([round(float(value), 2) for value in base]), "線 s0": round(line, 3),
                          "直したあとの重み（市場・s・線を超えた分）": str([round(float(value), 2) for value in fixed])})
            print(notes[-1], flush=True)
        previous = current
    table, before = pd.concat(tables, ignore_index=True), pd.concat(plains, ignore_index=True)
    text = ["# H25 組の点数の高いところの見込みを縮める直し（較正）", "", "JV-Data 由来の値を含むため Git の対象外。点数は確定の板で作った（診断）。", "",
            pd.DataFrame(notes).to_markdown(index=False), "",
            "## 1. 主な指標: 直した確率の、直す前の確率との差（当たった組の対数の確率。レースごと）", "",
            pd.DataFrame([{key: (value if key == "レース" else round(value, 5)) for key, value in day_mean_interval(np.concatenate(gains), np.concatenate(days)).items()}]).to_markdown(index=False), "",
            "## 2. 直した点数の上位 10% のレースの上積みと、残りのレースの上積みの差", "", pd.DataFrame([main_row(_FORM, table)]).to_markdown(index=False), "",
            "## 3. 直した点数の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(table)).to_markdown(index=False), "",
            "## 4. 直す前（H23 の数え直し。混ざりの無い点数）: 点数の上位 10% と残りの差", "", pd.DataFrame([main_row(_FORM, before)]).to_markdown(index=False), "",
            "## 5. 直す前の点数の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(before)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H25-高いところの見込みを縮める.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def fit_with_tail(combos: ComboYear, logs: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """（直す前の重み, 線 s0, 直したあとの重み）。直したあとの材料は、市場の対数・組の点数 s・s が線を超えた分。"""
    market = np.log(combos.q.astype(np.float64))
    winners, starts = combos.payout > 0, combos.starts[:-1]
    base = ConditionalLogit().fit(np.column_stack([market, logs]), winners, starts, np.array([1.0, 1.0, 0.5, 0.5]))
    score = logs @ base[1:]
    odds = combos.odds.astype(np.float64)
    line = float(np.quantile(score[(odds >= ODDS_RANGE[0]) & (odds < ODDS_RANGE[1])], 1.0 - _TOP_SHARE))
    fixed = ConditionalLogit().fit(np.column_stack([market, score, np.maximum(score - line, 0.0)]), winners, starts, np.array([base[0], 1.0, 0.0]))
    return base, line, fixed


def apply_with_tail(combos: ComboYear, logs: np.ndarray, base: np.ndarray, line: float, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """（直す前の確率, 直したあとの確率）。どちらもレースで合計 1。"""
    market = np.log(combos.q.astype(np.float64))
    starts = combos.starts[:-1]
    score = logs @ base[1:]
    plain = ConditionalLogit.probability(np.column_stack([market, logs]), base, starts)
    shrunk = ConditionalLogit.probability(np.column_stack([market, score, np.maximum(score - line, 0.0)]), fixed, starts)
    return plain, shrunk


if __name__ == "__main__":
    main()
