"""入口 H16: H15 の重ねた点数（倍率 ＋ 発走前の比 ＋ 動き）を、3連単の 1・2・3着の馬に掛けて、割安な組が増えるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h16_stacked_trifecta.py

確率 ∝ 確定の3連単の市場^w × exp(a×1着の馬の点数 + b×2着 + c×3着)。重みは 2026年1〜3月で決め、4〜9月に当てる。
先に ``h15_stacked_signals.py`` を動かしておく（前の期間の重みを当てた、馬ごとの点数を読む）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H16-重ねた点数を3連単に掛ける.md``。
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
from 帯狙いの検証2027.cycles.combo_parts import between, take_races, winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402

_YEAR, _FIT, _TEST = 2026, ("2026-01-01", "2026-03-31"), ("2026-04-01", "2026-09-30")
_MAX_NO = 18
#: 形（名前 → とっておいた表の列）。
_SPECS = {"H09 の倍率だけ": "multiplier", "重ねた点数（倍率＋発走前の比＋動き）": "stacked"}
_BASE, _MAIN = "H09 の倍率だけ", "重ねた点数（倍率＋発走前の比＋動き）"
_TILT_EDGES = (0.0, 1.0, 1.2, 1.38, 1.6, 2.0, np.inf)
_ODDS_RANGE = (100.0, 1000.0)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores = pd.read_parquet(CACHE / "H15-重ねた点数.parquet")
    combos, logs = _with_scores(ComboYearCache(COMBOS, CACHE).load(_YEAR), scores)
    fit_races, test_races = between(combos, *_FIT), between(combos, *_TEST)
    fit, test = take_races(combos, fit_races), take_races(combos, test_races)
    rows, gains, bands = [], {}, {}
    for name, column in _SPECS.items():
        fit_features, test_features = _features(fit, logs[column], combos, fit_races), _features(test, logs[column], combos, test_races)
        weights = ConditionalLogit().fit(fit_features, fit.payout > 0, fit.starts[:-1], np.ones(4))
        probability = ConditionalLogit.probability(test_features, weights, test.starts[:-1])
        gains[name] = winner_log(test, probability) - winner_log(test, test.q.astype(np.float64))
        known = np.isfinite(gains[name])
        rows.append({"形": name, **_rounded(day_mean_interval(gains[name][known], test.dates[known])), "決めた重み": str([round(float(value), 2) for value in weights])})
        bands[name] = _band_table(test, probability)
    difference = gains[_MAIN] - gains[_BASE]
    known = np.isfinite(difference)
    text = ["# H16 H15 の重ねた点数を、3連単の 1・2・3着の馬に掛ける", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"重みを決める: {fit.race_count} レース（{_FIT[0]}〜{_FIT[1]}）。当てる: {test.race_count} レース（{_TEST[0]}〜{_TEST[1]}）。", "",
            "## 1. 当たった組の対数の確率の、確定の市場そのままとの差（レースごと）", "", pd.DataFrame(rows).to_markdown(index=False), "",
            f"## 2. 「{_MAIN}」と「{_BASE}」の、同じレースでの差", "", pd.DataFrame([_rounded(day_mean_interval(difference[known], test.dates[known]))]).to_markdown(index=False), ""]
    for name, table in bands.items():
        text += [f"## 3. 合わせた確率 ÷ 市場の確率 の帯ごと（{name}。100〜1,000倍の組を確定オッズで 100円ずつ買ったとき）", "", table.to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H16-重ねた点数を3連単に掛ける.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _with_scores(combos: ComboYear, scores: pd.DataFrame) -> tuple[ComboYear, dict[str, np.ndarray]]:
    """点数が 1〜3着に置いた馬の全部でそろうレースだけの組の表と、形ごとの（行, 3）の点数。"""
    race_of = pd.Series(np.arange(combos.race_count), index=combos.rids.astype(str))
    known = scores[scores["race_id"].isin(race_of.index)]
    at = race_of.reindex(known["race_id"]).to_numpy()
    tables = {}
    for column in _SPECS.values():
        tables[column] = np.full((combos.race_count, _MAX_NO + 1), np.nan)
        tables[column][at, known["no"].to_numpy()] = known[column].to_numpy()
    rows_race, numbers = combos.race_of_row()[:, None], combos.h.astype(np.int64)
    complete = np.logical_and.reduceat(np.all([np.isfinite(table[rows_race, numbers]).all(axis=1) for table in tables.values()], axis=0), combos.starts[:-1])
    races = np.flatnonzero(complete)
    kept = take_races(combos, races)
    return kept, {column: table[races][kept.race_of_row()[:, None], kept.h.astype(np.int64)] for column, table in tables.items()}


def _features(part: ComboYear, logs: np.ndarray, combos: ComboYear, races: np.ndarray) -> np.ndarray:
    """``part``（``combos`` から ``races`` を取り出したもの）の材料: 市場の対数と、1〜3着の馬の点数。"""
    rows = np.concatenate([np.arange(combos.starts[at], combos.starts[at + 1]) for at in races])
    return np.column_stack([np.log(part.q.astype(np.float64)), logs[rows]])


def _band_table(combos: ComboYear, probability: np.ndarray) -> pd.DataFrame:
    tilt = probability / combos.q.astype(np.float64)
    odds = combos.odds.astype(np.float64)
    inside = (odds >= _ODDS_RANGE[0]) & (odds < _ODDS_RANGE[1])
    band = np.searchsorted(_TILT_EDGES, tilt, side="right") - 1
    days = combos.dates[combos.race_of_row()]
    rows = []
    for at in range(len(_TILT_EDGES) - 1):
        chosen = inside & (band == at)
        if not chosen.any():
            continue
        pay = combos.payout[chosen].astype(np.float64)
        interval = day_ratio_interval(pay, np.full(int(chosen.sum()), 100.0), days[chosen])
        rows.append({"合わせた確率 ÷ 市場（以上）": _TILT_EDGES[at], "組": int(chosen.sum()), "1レースあたりの組": round(float(chosen.sum()) / combos.race_count, 1),
                     "見込みの的中": round(float(probability[chosen].sum()), 1), "的中": int((pay > 0).sum()), "回収率": round(interval["比"], 3),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return pd.DataFrame(rows)


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
