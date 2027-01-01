"""入口 H48: 発走 10分前までの単勝の動きから、10分前 → 確定の動きを言い当てられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h48_final_odds_forecast.py

- 表は H07 と同じ（発走 120・60・30・10分前の断面がそろったレース）。前の期間で重みを決めて、後の期間（3か月ずつ）に当てる。
- 確定の見立て ∝ 10分前の市場^w × exp(b1×120→60分前の動き + b2×60→30分前の動き + b3×30→10分前の動き)。重みは、確定の市場との交差エントロピーで決める。
- 主な指標は、レースごとの KL（確定 ‖ 見立て）が、10分前の市場そのままより小さくなった分の平均。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H48-確定のオッズの見立て.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h07_odds_moves import snapshot_horses  # noqa: E402
from 帯狙いの検証2027.cycles.market_forecast_logit import MarketForecastLogit  # noqa: E402

#: 当てる期間の区切り（H07 と同じ）と、重みを決めるのに要るレースの数。
TEST_STARTS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2027-01-01")
_MIN_TRAIN_RACES = 300
#: 形の名前 → 材料（先頭は 10分前の市場の対数）。
SPECS = {"指数だけ（動きなし）": ["発走前"], "動き3つ": ["発走前", "120→60", "60→30", "30→10"], "120分前から10分前の動き1つ": ["発走前", "120→10"]}
MAIN = "動き3つ"
#: 単勝の払戻の割合（期待値の計算に使う。控除のあとに戻る分）。
_RETURN = 0.8
_BANDS = {"1番人気": (1, 1), "2〜5番人気": (2, 5), "6番人気から下": (6, 99)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = snapshot_horses()
    forecasts, weights = {}, {}
    for name in SPECS:
        forecasts[name], weights[name] = spec_forecast(horses, name)
    tested = np.isfinite(forecasts[MAIN])
    horses, forecasts = horses[tested].reset_index(drop=True), {name: value[tested] for name, value in forecasts.items()}
    horses["rank10"] = horses.groupby("race")["q10"].rank(ascending=False, method="first")
    text = ["# H48 確定の単勝のオッズの見立て（10分前までの動きから）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"当てたレース: {horses['race'].nunique()}（{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。", "",
            "## 主な指標: KL（確定 ‖ 見立て）が、10分前の市場そのままより小さくなった分（レースごとの平均。正なら確定に近い）", "",
            pd.DataFrame([gain_row(horses, forecasts[name], horses["q10"].to_numpy(), name, "10分前そのまま") for name in SPECS]
                         + [gain_row(horses, forecasts[MAIN], forecasts["指数だけ（動きなし）"], MAIN, "指数だけ（動きなし）")]).to_markdown(index=False), "",
            "## 決めた重み（期間ごと。先頭は 10分前の市場の指数）", "", pd.DataFrame({name: [str(np.round(value, 3).tolist()) for value in values] for name, values in weights.items()}).to_markdown(), "",
            "## 人気の帯ごと（10分前の人気）: 確定との食い違いの大きさ（|log(確定 ÷ 見立て)| の平均）", "", pd.DataFrame(band_rows(horses, forecasts[MAIN])).to_markdown(index=False), "",
            "## 期待値（予想の1着の確率 × 0.8 ÷ 市場の確率）が 1.0 以上の馬: 確定でも 1.0 以上に残る割合", "", pd.DataFrame(value_rows(horses, forecasts[MAIN])).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H48-確定のオッズの見立て.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def spec_forecast(horses: pd.DataFrame, name: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """形 ``name``（``SPECS`` の名前）の、確定の市場の見立て（当てていない行は NaN）と、期間ごとの重み。"""
    materials = {"発走前": np.log(horses["q10"].to_numpy()), "120→60": np.log(horses["q60"] / horses["q120"]).to_numpy(),
                 "60→30": np.log(horses["q30"] / horses["q60"]).to_numpy(), "30→10": np.log(horses["q10"] / horses["q30"]).to_numpy(),
                 "120→10": np.log(horses["q10"] / horses["q120"]).to_numpy()}
    return forward_forecast(horses, np.column_stack([materials[item] for item in SPECS[name]]))


def forward_forecast(horses: pd.DataFrame, features: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """前の期間で重みを決めて、後の期間に当てた見立ての確率（当てていない行は NaN）と、期間ごとの重み。"""
    race, date, target = horses["race"].to_numpy(), horses["date"].to_numpy(), horses["q_final"].to_numpy()
    forecast, fitted = np.full(len(horses), np.nan), []
    for first, last in zip(TEST_STARTS[:-1], TEST_STARTS[1:]):
        train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
        if len(np.unique(race[train])) < _MIN_TRAIN_RACES or len(test) == 0:
            continue
        weights = MarketForecastLogit().fit(features[train], target[train], race_starts(race[train]), np.eye(features.shape[1])[0])
        forecast[test] = MarketForecastLogit.probability(features[test], weights, race_starts(race[test]))
        fitted.append(weights)
    return forecast, fitted


def gain_row(horses: pd.DataFrame, forecast: np.ndarray, baseline: np.ndarray, name: str, against: str) -> dict[str, object]:
    """レースごとの KL（確定 ‖ 基準）− KL（確定 ‖ 見立て）の平均と、開催日ごとの引き直し。"""
    final = horses["q_final"].to_numpy()
    per_race = pd.Series(final * (np.log(forecast) - np.log(baseline))).groupby(horses["race"].to_numpy()).sum()
    days = horses.groupby("race")["date"].first().reindex(per_race.index)
    row = day_mean_interval(per_race.to_numpy(), days.to_numpy())
    base = float(pd.Series(final * (np.log(final) - np.log(baseline))).groupby(horses["race"].to_numpy()).sum().mean())
    return {"形": name, "比べる相手": against, "レース": row["レース"], "相手の KL": round(base, 5), "小さくなった分": round(row["平均"], 5), "90%の幅（下）": round(row["90%の幅（下）"], 5),
            "90%の幅（上）": round(row["90%の幅（上）"], 5), "片側のp": round(row["片側のp"], 5)}


def band_rows(horses: pd.DataFrame, forecast: np.ndarray) -> list[dict[str, object]]:
    final, before = horses["q_final"].to_numpy(), horses["q10"].to_numpy()
    rows = []
    for name, (low, high) in _BANDS.items():
        band = horses["rank10"].between(low, high).to_numpy()
        rows.append({"帯": name, "馬": int(band.sum()), "10分前そのまま": round(float(np.abs(np.log(final[band] / before[band])).mean()), 4),
                     "見立て": round(float(np.abs(np.log(final[band] / forecast[band])).mean()), 4),
                     "確定 ÷ 10分前（平均）": round(float(np.mean(final[band] / before[band])), 4), "確定 ÷ 見立て（平均）": round(float(np.mean(final[band] / forecast[band])), 4)})
    return rows


def value_rows(horses: pd.DataFrame, forecast: np.ndarray) -> list[dict[str, object]]:
    """10分前の市場で期待値 1.0 以上の馬と、見立ての市場でも 1.0 以上の馬の、確定での期待値。"""
    model, final, before = horses["model_win"].to_numpy(), horses["q_final"].to_numpy(), horses["q10"].to_numpy()
    value10, value_forecast, value_final = _RETURN * model / before, _RETURN * model / forecast, _RETURN * model / final
    rows = []
    for name, picked in (("10分前の市場で 1.0 以上", value10 >= 1.0), ("見立ての市場でも 1.0 以上", (value10 >= 1.0) & (value_forecast >= 1.0)),
                         ("10分前は 1.0 以上・見立てでは 1.0 未満", (value10 >= 1.0) & (value_forecast < 1.0))):
        rows.append({"選び方": name, "馬": int(picked.sum()), "確定でも 1.0 以上の割合": round(float((value_final[picked] >= 1.0).mean()), 3) if picked.any() else np.nan,
                     "10分前の期待値の平均": round(float(value10[picked].mean()), 3) if picked.any() else np.nan,
                     "確定の期待値の平均": round(float(value_final[picked].mean()), 3) if picked.any() else np.nan})
    return rows


if __name__ == "__main__":
    main()
