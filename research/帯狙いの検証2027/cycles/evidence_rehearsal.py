"""入口（練習）: いつ見てもよい数え方（``sequential_evidence.py``）を過去の年に当てて、線を超えるまでの月数と、差が無い世界で超えてしまう割合を見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/evidence_rehearsal.py

- 先に ``h37_stage_scores_trifecta.py``（段ごとの点数）と ``h36_regular_forecast.py`` の読む表をそろえておく。
- 仮説の確かめではない（結果はもう見た期間）。次に値を固定する案を、どの数え方で確かめるかを決めるための練習。
- 3連単: 段ごとの点数を足した形（H40 と同じ作り。重みは前の年の板）と、確定の3連単の市場。
- 通常予想: 1着の段の点数を足した形（H42 と同じ作り）と、予想そのまま。
- 差が無い世界: 勝ち馬を (1) 市場の確率どおりに、(2) 2つの形の当たり方が平均でちょうど同じになる確率で、くり返し引き直す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/途中で見てもよい数え方の練習.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h36_regular_forecast import STAGE_FORM, form_probabilities, in_span, regular_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FORMS, STAGE_COLUMNS, features_of, stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.sequential_evidence import NO_START, crossing, evidence_logs, stake_rates, start_from, worst_gaps  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import stacked_horses  # noqa: E402

#: 線の名前 → 元手の倍率（1 ÷ (0.05 ÷ 案の数)）。
LINES = {"案が1つ（20倍）": 20.0, "案が4つ（80倍）": 80.0}
#: 差が無い世界を作る年と、引き直す回数・乱数の種。
NULL_YEAR, WORLDS, SEED = 2025, 2000, 20270102
_MAX_HORSES = 18


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    trifecta = trifecta_gaps()
    regular = regular_gaps()
    text = ["# いつ見てもよい数え方の練習", "", "JV-Data 由来の値を含むため Git の対象外。仮説の確かめではない（結果をもう見た期間に当てただけ）。", "",
            "## 3連単（段ごとの点数を足した形と、確定の市場）", "", pd.DataFrame(year_rows(trifecta)).to_markdown(index=False), "",
            "## 通常予想（1着の段の点数を足した形と、予想そのまま。2026年1月〜9月）", "", pd.DataFrame([season_row("2026年", regular, NO_START)]).to_markdown(index=False), "",
            f"## 差が無い世界で、線を超えてしまう割合（{NULL_YEAR}年のレース・単勝の市場と 1着の段の点数・{WORLDS:,}回）", "", pd.DataFrame(null_rows()).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "途中で見てもよい数え方の練習.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def trifecta_gaps() -> pd.DataFrame:
    """列: date・gap（レースごとの x）・worst（起こりうる最悪の x）。年ごとに、前の年の板で決めた重みで当てる。走った順。"""
    scores, cache, parts = stage_scores(), ComboYearCache(COMBOS, CACHE), FORMS["段ごとの点数（登録した形）"]
    rows, previous = [], None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, STAGE_COLUMNS)
        if previous is not None:
            weights = ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            combos = current[0]
            probability, market = ConditionalLogit.probability(features_of(current, parts), weights, combos.starts[:-1]), combos.q.astype(np.float64)
            rows.append(pd.DataFrame({"race_id": combos.rids.astype(str), "date": combos.dates, "gap": winner_log(combos, probability) - winner_log(combos, market),
                                      "worst": worst_gaps(np.log(probability) - np.log(market), combos.starts[:-1])}))
            print(year, len(rows[-1]), flush=True)
        previous = current
    return in_order(pd.concat(rows, ignore_index=True))


def regular_gaps() -> pd.DataFrame:
    """通常予想の分（2026年1月〜9月）。列は ``trifecta_gaps`` と同じ。"""
    frame = regular_horses()
    chances = form_probabilities(frame)[0]
    keep = in_span(frame, "当てる")
    part = frame[keep].reset_index(drop=True)
    gaps = np.log(chances[STAGE_FORM][keep]) - np.log(chances["予想そのまま"][keep])
    starts, won = race_starts(part["race_id"].to_numpy()), part["won"].to_numpy(dtype=bool)
    return in_order(pd.DataFrame({"race_id": part["race_id"].to_numpy()[starts], "date": part["date"].to_numpy()[starts],
                                  "gap": np.add.reduceat(np.where(won, gaps, 0.0), starts) / np.maximum(np.add.reduceat(won.astype(float), starts), 1.0), "worst": worst_gaps(gaps, starts)}))


def in_order(table: pd.DataFrame) -> pd.DataFrame:
    """当たりが板に無いレースを除き、開催日・レースの順に並べる。"""
    return table[table["gap"].notna()].sort_values(["date", "race_id"], kind="stable").reset_index(drop=True)


def year_rows(table: pd.DataFrame) -> list[dict[str, object]]:
    """年ごとに、元手 1 から始めて数える。始めの見込みは、それより前の年の x。"""
    years = table["date"].dt.year
    return [season_row(f"{year}年", table[years == year], start_from(table.loc[years < year, "gap"].to_numpy())) for year in sorted(years.unique())]


def season_row(name: str, part: pd.DataFrame, start: tuple[float, float, float]) -> dict[str, object]:
    gaps, days = part["gap"].to_numpy(), part["date"].to_numpy()
    logs = evidence_logs(gaps, stake_rates(gaps, part["worst"].to_numpy(), days, start))
    first, half = pd.Timestamp(days[0]), pd.Timestamp(days[0]) + pd.DateOffset(months=6)
    row = {"期間": name, "レース": len(part), "x の平均": round(float(gaps.mean()), 4), "x の散らばり": round(float(gaps.std()), 3),
           "半年での元手": _times(logs[days <= np.datetime64(half)][-1]), "終わりでの元手": _times(logs[-1]), "いちばん減ったとき": _times(logs.min())}
    for line, value in LINES.items():
        at = crossing(logs, value)
        row[line] = "届かない" if at is None else f"{at + 1:,} レース目（{(pd.Timestamp(days[at]) - first).days / 30.4:.1f} か月）"
    return row


def _times(log: float) -> str:
    return f"{np.exp(log):,.2f} 倍" if log < np.log(1e6) else f"10 の {log / np.log(10):.0f} 乗倍"


def null_rows() -> list[dict[str, object]]:
    """差が無い世界を ``WORLDS`` 回作り、1年のどこかで線を超えた割合を数える。"""
    horses = complete_races(stacked_horses().merge(stage_scores()[["race_id", "no", "s1"]], on=["race_id", "no"]), ["q_final", "s1"])
    year = horses["date"].dt.year
    before, target = horses[(year < NULL_YEAR) & (year >= YEARS[1])], horses[year == NULL_YEAR].reset_index(drop=True)
    start = start_from(_real_gaps(before.reset_index(drop=True)))
    starts = race_starts(target["race_id"].to_numpy())
    base = _share(target["q_final"].to_numpy(), starts)
    gaps = np.log(_share(base * np.exp(target["s1"].to_numpy()), starts)) - np.log(base)
    days, worst = target["date"].to_numpy()[starts], worst_gaps(gaps, starts)
    same = _same_scale(base, target["s1"].to_numpy(), gaps, starts)
    worlds = {"勝ち馬は市場の確率どおり": base, f"2つの形の当たり方がちょうど同じ（点数の効きが {same:.2f} 倍）": _share(base * np.exp(same * target["s1"].to_numpy()), starts)}
    rows = []
    for name, truth in worlds.items():
        peaks = _peaks(truth, gaps, starts, days, worst, start)
        rows.append({"世界": name, "x の平均": round(float((truth * gaps).sum() / len(starts)), 4), **{line: f"{(peaks >= np.log(value)).mean():.2%}（上限 {1 / value:.2%}）" for line, value in LINES.items()}})
    return rows


def _real_gaps(frame: pd.DataFrame) -> np.ndarray:
    starts, won = race_starts(frame["race_id"].to_numpy()), frame["won"].to_numpy(dtype=bool)
    base = _share(frame["q_final"].to_numpy(), starts)
    return (np.log(_share(base * np.exp(frame["s1"].to_numpy()), starts)) - np.log(base))[won]


def _share(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レースごとに合計 1 にそろえる。"""
    return values / np.repeat(np.add.reduceat(values, starts), np.diff(np.append(starts, len(values))))


def _same_scale(base: np.ndarray, score: np.ndarray, gaps: np.ndarray, starts: np.ndarray) -> float:
    """勝ち馬の確率 ∝ 市場 × exp(k × 点数) のとき、x の平均が 0 になる k（はさみうちで求める）。"""
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if (_share(base * np.exp(middle * score), starts) * gaps).sum() < 0 else (low, middle)
    return (low + high) / 2


def _peaks(truth: np.ndarray, gaps: np.ndarray, starts: np.ndarray, days: np.ndarray, worst: np.ndarray, start: tuple[float, float, float]) -> np.ndarray:
    """``truth`` の確率で勝ち馬を引き直した1年ごとの、元手の対数のいちばん高いところ。"""
    sizes = np.diff(np.append(starts, len(truth)))
    chances = np.zeros((len(starts), _MAX_HORSES))
    chances[np.repeat(np.arange(len(starts)), sizes), np.arange(len(truth)) - np.repeat(starts, sizes)] = truth
    ends = chances.cumsum(axis=1)
    rng, peaks = np.random.default_rng(SEED), np.empty(WORLDS)
    for world in range(WORLDS):
        chosen = np.minimum((ends < rng.random(len(starts))[:, None]).sum(axis=1), sizes - 1)
        drawn = gaps[starts + chosen]
        peaks[world] = evidence_logs(drawn, stake_rates(drawn, worst, days, start)).max()
    return peaks


if __name__ == "__main__":
    main()
