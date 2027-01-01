"""入口 H09: 確定の単勝の市場が読み違えている分だけを学ぶモデルを作り、学習に使っていない年で確かめる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h09_market_residual.py

- 出発点は確定の単勝の市場の勝率（レースで合計 1）。材料は、そのレースのオッズを含まない列だけ。目的は1着。
- 3回に分けて学び直す（当てる年の2年前までで学習・前の年で止めどきを決める・その年に当てる）。木の数や葉の数の値は1通りだけ。
- 主な指標は、確率 ∝ 確定の市場 × モデルの倍率（重みは付けない）の、勝ち馬の対数の確率の、確定の市場そのままとの差。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H09-確定の市場の残りを学ぶ.md`` と、馬ごとの倍率（``cache/H09-市場の残りの倍率.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import TABLE, race_day_horses  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, as_categories, logit  # noqa: E402

_SOURCE = REPORTS / "既存モデルの改善"
#: そのレースのオッズから作った列（材料から外す）。前走の人気や、騎手などの過去の成績と市場の差は、発走前に決まっているので残す。
ODDS_COLUMNS = ("単勝オッズ", "人気順位", "オッズから見た勝率", "オッズから見た3着以内率", "3連単から見た勝率と単勝の比（log）", "馬単から見た勝率と単勝の比（log）",
                 "3連複から見た3着以内率と単勝の比（log）", "馬連から見た2着以内率と単勝の比（log）", "ワイドから見た3着以内率と単勝の比（log）",
                 "複勝から見た3着以内率と単勝の比（log）")
#: 当てる年。学習はその2年前まで、止めどきは前の年で決める。
_TEST_YEARS = (2024, 2025, 2026)
_VALUE_LINES = (1.1, 1.25, 1.5)
_FLOOR = 1e-6


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    horses = race_day_horses(_SOURCE)
    features = as_categories(pd.read_pickle(_SOURCE / TABLE / "features.pkl").drop(columns=list(ODDS_COLUMNS)))
    usable = horses["q_final"].notna().to_numpy()
    start = logit(horses["q_final"].to_numpy())
    year = horses["date"].dt.year.to_numpy()
    horses["multiplier"] = np.nan
    notes = []
    for test_year in _TEST_YEARS:
        train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
        horses.loc[test, "multiplier"], rounds = ResidualTrainer().fit_predict(features, horses["won"].to_numpy(), start, train, valid, test)
        notes.append({"当てる年": test_year, "学習の行": int(train.sum()), "止めどきの行": int(valid.sum()), "当てる行": int(test.sum()), "木の数": rounds})
        print(notes[-1], flush=True)
    scored = _scored(horses)
    scored.drop(columns=["row"]).to_parquet(CACHE / "H09-市場の残りの倍率.parquet", index=False)
    text = ["# H09 確定の単勝の市場が読み違えている分だけを学ぶモデル（材料にそのレースのオッズを入れない）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"材料の数: {features.shape[1]}。", "", pd.DataFrame(notes).to_markdown(index=False), "",
            "## 1. 勝ち馬に付けていた確率の対数の、確定の市場そのままとの差（レースごと）", "", pd.DataFrame(_gains(scored)).to_markdown(index=False), "",
            "## 2. 倍率（合わせた確率 ÷ 確定の市場）が線以上の馬を、確定オッズで 100円ずつ買ったとき", "", pd.DataFrame(_value_rows(scored)).to_markdown(index=False), "",
            "## 3. 倍率の広がり（当てた馬の全部）", "", scored["ratio"].describe(percentiles=[0.01, 0.1, 0.5, 0.9, 0.99]).round(3).to_frame("倍率").T.to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H09-確定の市場の残りを学ぶ.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _scored(horses: pd.DataFrame) -> pd.DataFrame:
    """当てた年の、倍率が全部の馬でそろい勝ち馬が1頭のレースだけにして、合わせた確率（レースで合計 1）と倍率の比を付ける。"""
    scored = horses[horses["multiplier"].notna()]
    by_race = scored.groupby("race_id")["won"].transform("sum")
    scored = scored[by_race == 1].sort_values(["date", "race_id", "no"], kind="stable").reset_index(drop=True)
    raw = 1.0 / (1.0 + np.exp(-(logit(scored["q_final"].to_numpy()) + scored["multiplier"].to_numpy())))
    scored["p"] = raw / pd.Series(raw).groupby(scored["race_id"]).transform("sum").to_numpy()
    scored["ratio"] = scored["p"] / scored["q_final"]
    return scored


def _gains(scored: pd.DataFrame) -> list[dict[str, object]]:
    """年ごとと合計の差。あわせて、重みを付けた形（前の年までの当てた分で決めた重みを次の年に当てる）も並べる。"""
    won = scored["won"].to_numpy()
    gain = np.log(scored["p"].to_numpy()[won]) - np.log(scored["q_final"].to_numpy()[won])
    days = scored["date"].to_numpy()[won]
    years = scored["date"].dt.year.to_numpy()[won]
    rows = [{"形": "倍率そのまま", "年": "合計", **_rounded(day_mean_interval(gain, days))}]
    rows += [{"形": "倍率そのまま", "年": str(value), **_rounded(day_mean_interval(gain[years == value], days[years == value]))} for value in _TEST_YEARS]
    weighted = _weighted_gain(scored)
    rows.append({"形": "重みを前の年で決めた（2025年と2026年に当てる）", "年": "合計", **_rounded(day_mean_interval(weighted["gain"], weighted["days"])),
                 "決めた重み": weighted["weights"]})
    return rows


def _weighted_gain(scored: pd.DataFrame) -> dict[str, object]:
    """確率 ∝ 確定の市場^a × 倍率^b。a・b は前の年までに当てた分で決める。"""
    year = scored["date"].dt.year.to_numpy()
    features = np.column_stack([np.log(scored["q_final"].to_numpy()), scored["multiplier"].to_numpy()])
    won = scored["won"].to_numpy()
    gains, days, notes = [], [], []
    for test_year in _TEST_YEARS[1:]:
        train, test = year < test_year, year == test_year
        weights = ConditionalLogit().fit(features[train], won[train], _starts(scored[train]), np.ones(2))
        probability = ConditionalLogit.probability(features[test], weights, _starts(scored[test]))
        gains.append(np.log(probability[won[test]]) - np.log(scored["q_final"].to_numpy()[test][won[test]]))
        days.append(scored["date"].to_numpy()[test][won[test]])
        notes.append([round(float(value), 2) for value in weights])
    return {"gain": np.concatenate(gains), "days": np.concatenate(days), "weights": str(notes)}


def _value_rows(scored: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for line in _VALUE_LINES:
        chosen = scored[scored["ratio"] >= line]
        pay = np.where(chosen["won"], chosen["final_odds"], 0.0)
        interval = day_ratio_interval(pay, np.ones(len(chosen)), chosen["date"].to_numpy()) if len(chosen) else {"比": 0.0, "90%の幅（下）": 0.0, "90%の幅（上）": 0.0}
        rows.append({"線": line, "頭": len(chosen), "的中": int(chosen["won"].sum()), "見込みの的中": round(float(chosen["p"].sum()), 1),
                     "回収率": round(interval["比"], 3), "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _starts(frame: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(frame["race_id"].to_numpy() != frame["race_id"].shift().to_numpy())


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
