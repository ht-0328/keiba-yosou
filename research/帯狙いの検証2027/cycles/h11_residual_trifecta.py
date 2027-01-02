"""入口 H11・H12・H13: 確定の市場の読み違いを学んだ倍率を、3連単の 1・2・3着の馬に掛けて、割安な組を選べるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h11_residual_trifecta.py

確率 ∝ 確定の3連単の市場^w × exp(Σ 重み × 着順ごとの馬の倍率の対数)。重みは 2024年で決め、2025年1月〜2026年9月に当てる。
先に ``h09_market_residual.py``（長い表の1着の倍率）・``h12_residual_pre_table.py``（短い表の1着・3着以内の倍率）・
``h13_residual_common.py``（両方の表にある材料で長い表から学んだ倍率）を動かしておく。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H11-倍率を3連単に掛ける.md``。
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
from 帯狙いの検証2027.cycles.combo_parts import take_races, winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402

_FIT_YEAR, _TEST_YEARS = 2024, (2025, 2026)
_MAX_NO = 18
#: 倍率の出どころ（名前 → とっておいた表と列）。
_SOURCES = {"長": ("H09-市場の残りの倍率.parquet", "multiplier"), "1着": ("H12-市場の残りの倍率.parquet", "g_win"), "3着内": ("H12-市場の残りの倍率.parquet", "g_top3"),
            "共1着": ("H13-市場の残りの倍率.parquet", "g_win"), "共3着内": ("H13-市場の残りの倍率.parquet", "g_top3")}
#: 形ごとの材料（市場の対数のあとに付ける、（倍率の出どころ, 着順））。
_SPECS = {
    "市場だけ": (),
    "H11: 長い表の倍率を1着の馬に": (("長", 0),),
    "H11: 長い表の倍率を3頭に": (("長", 0), ("長", 1), ("長", 2)),
    "H12: 1着の倍率を3頭に": (("1着", 0), ("1着", 1), ("1着", 2)),
    "H12: 1着の馬に1着の倍率・2着と3着の馬に3着以内の倍率": (("1着", 0), ("3着内", 1), ("3着内", 2)),
    "両方（H11 の形 ＋ H12 の形）": (("長", 0), ("長", 1), ("長", 2), ("1着", 0), ("3着内", 1), ("3着内", 2)),
    "H13: 1着の倍率を3頭に": (("共1着", 0), ("共1着", 1), ("共1着", 2)),
    "H13: 1着の倍率を3頭に＋3着以内の倍率を2着と3着の馬に": (("共1着", 0), ("共1着", 1), ("共1着", 2), ("共3着内", 1), ("共3着内", 2)),
}
_BANDED = ("H11: 長い表の倍率を3頭に", "両方（H11 の形 ＋ H12 の形）", "H13: 1着の倍率を3頭に", "H13: 1着の倍率を3頭に＋3着以内の倍率を2着と3着の馬に")
#: 同じレースで差を見る組（形, 比べる相手）。
_PAIRS = (("H12: 1着の馬に1着の倍率・2着と3着の馬に3着以内の倍率", "H11: 長い表の倍率を3頭に"), ("両方（H11 の形 ＋ H12 の形）", "H11: 長い表の倍率を3頭に"),
          ("H13: 1着の倍率を3頭に", "H11: 長い表の倍率を3頭に"), ("H13: 1着の倍率を3頭に＋3着以内の倍率を2着と3着の馬に", "H13: 1着の倍率を3頭に"),
          ("H13: 1着の倍率を3頭に＋3着以内の倍率を2着と3着の馬に", "H11: 長い表の倍率を3頭に"))
#: 2段目の帯（合わせた確率 ÷ 市場の確率。1.38 は 3連単の期待値 1.0 に当たる）と、オッズの範囲。
_TILT_EDGES = (0.0, 1.0, 1.2, 1.38, 1.6, np.inf)
_ODDS_RANGES = {"100〜1,000倍": (100.0, 1000.0), "1,000倍以上": (1000.0, np.inf), "100倍未満": (0.0, 100.0)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    multipliers = _multipliers()
    cache = ComboYearCache(COMBOS, CACHE)
    fit, fit_logs = _year(cache.load(_FIT_YEAR), multipliers)
    tests = [_year(cache.load(year), multipliers) for year in _TEST_YEARS]
    days = np.concatenate([combos.dates for combos, _ in tests])
    gains, rows, bands = {}, [], {}
    for name, parts in _SPECS.items():
        weights = ConditionalLogit().fit(_features(fit, fit_logs, parts), fit.payout > 0, fit.starts[:-1], np.append(1.0, np.ones(len(parts))))
        probabilities = [ConditionalLogit.probability(_features(combos, logs, parts), weights, combos.starts[:-1]) for combos, logs in tests]
        gains[name] = np.concatenate([winner_log(combos, probability) - winner_log(combos, combos.q.astype(np.float64))
                                      for (combos, _), probability in zip(tests, probabilities)])
        known = np.isfinite(gains[name])
        rows.append({"形": name, **_rounded(day_mean_interval(gains[name][known], days[known])), "決めた重み": str([round(float(value), 2) for value in weights])})
        if name in _BANDED:
            bands[name] = pd.concat([_band_rows(combos, probability) for (combos, _), probability in zip(tests, probabilities)])
    text = ["# H11・H12・H13 確定の市場の読み違いを学んだ倍率を、3連単の 1・2・3着の馬に掛ける", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"重みを決める: {_FIT_YEAR}年の {fit.race_count} レース。当てる: {len(days)} レース（2025年1月〜2026年9月）。", "",
            "## 1. 当たった組の対数の確率の、確定の市場そのままとの差（レースごと）", "", pd.DataFrame(rows).to_markdown(index=False), "",
            "## 2. 形どうしの差（同じレースで比べる）", "", pd.DataFrame(_against_base(gains, days)).to_markdown(index=False), ""]
    for name, frame in bands.items():
        text += [f"## 3. 合わせた確率 ÷ 市場の確率 の帯ごと（{name}。確定オッズで 100円ずつ買ったとき）", "", _band_table(frame).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H11-倍率を3連単に掛ける.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _multipliers() -> pd.DataFrame:
    """馬ごとの倍率の対数（列は ``_SOURCES`` の名前）。"""
    frames = [pd.read_parquet(CACHE / file, columns=["race_id", "no", column]).rename(columns={column: name}).set_index(["race_id", "no"])
              for name, (file, column) in _SOURCES.items()]
    return pd.concat(frames, axis=1, join="inner").reset_index()


def _year(combos: ComboYear, multipliers: pd.DataFrame) -> tuple[ComboYear, dict[str, np.ndarray]]:
    """倍率が 1〜3着に置いた馬の全部でそろうレースだけの組の表と、出どころごとの（行, 3）の倍率の対数。"""
    race_of = pd.Series(np.arange(combos.race_count), index=combos.rids.astype(str))
    known = multipliers[multipliers["race_id"].isin(race_of.index)]
    at = race_of.reindex(known["race_id"]).to_numpy()
    tables = {}
    for name in _SOURCES:
        tables[name] = np.full((combos.race_count, _MAX_NO + 1), np.nan)
        tables[name][at, known["no"].to_numpy()] = known[name].to_numpy()
    rows_race, numbers = combos.race_of_row()[:, None], combos.h.astype(np.int64)
    complete = np.logical_and.reduceat(np.all([np.isfinite(table[rows_race, numbers]).all(axis=1) for table in tables.values()], axis=0), combos.starts[:-1])
    races = np.flatnonzero(complete)
    kept = take_races(combos, races)
    return kept, {name: table[races][kept.race_of_row()[:, None], kept.h.astype(np.int64)] for name, table in tables.items()}


def _features(combos: ComboYear, logs: dict[str, np.ndarray], parts: tuple[tuple[str, int], ...]) -> np.ndarray:
    return np.column_stack([np.log(combos.q.astype(np.float64))] + [logs[source][:, place] for source, place in parts])


def _against_base(gains: dict[str, np.ndarray], days: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for name, base in _PAIRS:
        difference = gains[name] - gains[base]
        known = np.isfinite(difference)
        rows.append({"形": name, "比べる相手": base, **_rounded(day_mean_interval(difference[known], days[known]))})
    return rows


def _band_rows(combos: ComboYear, probability: np.ndarray) -> pd.DataFrame:
    """組ごとの、帯・オッズ・開催日・見込み・払戻（あとで帯ごとにまとめる）。"""
    tilt = probability / combos.q.astype(np.float64)
    return pd.DataFrame({"band": np.searchsorted(_TILT_EDGES, tilt, side="right") - 1, "odds": combos.odds.astype(np.float64),
                         "day": combos.dates[combos.race_of_row()], "p": probability, "pay": combos.payout.astype(np.float64)})


def _band_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for title, (low, high) in _ODDS_RANGES.items():
        inside = frame[(frame["odds"] >= low) & (frame["odds"] < high)]
        for band in range(len(_TILT_EDGES) - 1):
            part = inside[inside["band"] == band]
            if part.empty:
                continue
            interval = day_ratio_interval(part["pay"].to_numpy(), np.full(len(part), 100.0), part["day"].to_numpy())
            rows.append({"オッズ": title, "合わせた確率 ÷ 市場（以上）": _TILT_EDGES[band], "組": len(part), "見込みの的中": round(float(part["p"].sum()), 1),
                         "的中": int((part["pay"] > 0).sum()), "回収率": round(interval["比"], 3),
                         "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return pd.DataFrame(rows)


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
