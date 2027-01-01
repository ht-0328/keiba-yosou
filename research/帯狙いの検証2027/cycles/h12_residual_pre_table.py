"""入口 H12: 確定の市場の読み違いを学ぶモデル（1着・3着以内）を、2026年12月13日まである表で作る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h12_residual_pre_table.py

- 表は、研究「発走前のオッズで学び直す」の学習用の表（2021年8月〜2026年12月13日）。材料は、そのレースのオッズを含まない列だけ。
- 出発点は、確定の単勝の市場の勝率（1着）と、そこから Harville の式で出した3着以内の確率（3着以内）。
- 3回に分けて学び直す（当てる年の2年前までで学習・前の年で止めどきを決める・その年に当てる）。学習の値は H09 と同じ。
3連単での確かめは ``h11_residual_trifecta.py`` が読む。
出るもの（Git 対象外）: ``cache/H12-市場の残りの倍率.parquet`` と ``reports/帯狙い/2027検証/研究/H12-倍率のモデル（12月まで）.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h09_market_residual import ODDS_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.harville_top3 import harville_top3  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, as_categories, logit  # noqa: E402

_TABLE = REPORTS / "発走前のオッズで学び直す" / "tables" / "発走前.pkl"
_TEST_YEARS = (2024, 2025, 2026)
#: 目的（列の名前, 学習用の表の目的変数, 出発点の列）。
_TARGETS = (("g_win", "1着", "q_final"), ("g_top3", "3着以内", "top3_final"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    data = pd.read_pickle(_TABLE)
    features = as_categories(data.features.drop(columns=[name for name in ODDS_COLUMNS if name in data.features.columns]).reset_index(drop=True))
    horses = _horses(data)
    usable = horses["q_final"].notna().to_numpy()
    year = horses["date"].dt.year.to_numpy()
    notes = []
    for column, target, base in _TARGETS:
        horses[column] = np.nan
        start, label = logit(horses[base].to_numpy()), data.targets[target].to_numpy() == 1
        for test_year in _TEST_YEARS:
            train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
            horses.loc[test, column], rounds = ResidualTrainer().fit_predict(features, label, start, train, valid, test)
            notes.append({"目的": target, "当てる年": test_year, "学習の行": int(train.sum()), "止めどきの行": int(valid.sum()), "当てる行": int(test.sum()), "木の数": rounds})
            print(notes[-1], flush=True)
    scored = horses[horses["g_win"].notna()].reset_index(drop=True)
    scored.to_parquet(CACHE / "H12-市場の残りの倍率.parquet", index=False)
    text = ["# H12 確定の市場の読み違いを学ぶモデル（1着・3着以内。2026年12月13日まである表）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"材料の数: {features.shape[1]}。", "", pd.DataFrame(notes).to_markdown(index=False), "",
            "## 勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差（1着の倍率そのまま。レースごと）", "", pd.DataFrame(_win_gains(scored)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H12-倍率のモデル（12月まで）.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _horses(data) -> pd.DataFrame:
    """馬の単位の表: race_id・date・no・won・placed（3着以内）・final_odds・q_final（レースで合計 1）・top3_final（Harville の3着以内の確率）。"""
    frame = pd.DataFrame({
        "race_id": data.ids["レースID"].to_numpy(), "date": data.ids["開催日"].to_numpy().astype("datetime64[D]"), "no": data.ids["馬番"].to_numpy(),
        "won": data.targets["1着"].to_numpy() == 1, "placed": data.targets["3着以内"].to_numpy() == 1,
        "final_odds": data.evaluation["確定の単勝オッズ"].to_numpy(dtype=float),
    })
    inverse = 1.0 / frame["final_odds"].where(frame["final_odds"] > 0)
    frame["q_final"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    frame["top3_final"] = frame.groupby("race_id")["q_final"].transform(_top3)
    return frame


def _top3(win: pd.Series) -> np.ndarray:
    """1レースの3着以内の確率（確定の単勝の無い馬は NaN のまま）。"""
    result = np.full(len(win), np.nan)
    known = win.notna().to_numpy()
    if known.sum() >= 3:
        result[known] = harville_top3(win.to_numpy()[known])
    return result


def _win_gains(scored: pd.DataFrame) -> list[dict[str, object]]:
    raw = 1.0 / (1.0 + np.exp(-(logit(scored["q_final"].to_numpy()) + scored["g_win"].to_numpy())))
    probability = raw / pd.Series(raw).groupby(scored["race_id"].to_numpy()).transform("sum").to_numpy()
    one_winner = scored.groupby("race_id")["won"].transform("sum").to_numpy() == 1
    won = scored["won"].to_numpy() & one_winner & scored["q_final"].notna().to_numpy()
    gain = np.log(probability[won]) - np.log(scored["q_final"].to_numpy()[won])
    days, years = scored["date"].to_numpy()[won], scored["date"].dt.year.to_numpy()[won]
    early = days < np.datetime64("2026-10-01")
    rows = [{"期間": "合計", **_rounded(day_mean_interval(gain, days))}]
    rows += [{"期間": str(value), **_rounded(day_mean_interval(gain[years == value], days[years == value]))} for value in _TEST_YEARS]
    rows.append({"期間": "2025年1月〜2026年9月（H09 と同じ期間）", **_rounded(day_mean_interval(gain[(years >= 2025) & early], days[(years >= 2025) & early]))})
    rows.append({"期間": "2026年10月〜12月13日", **_rounded(day_mean_interval(gain[~early], days[~early]))})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
