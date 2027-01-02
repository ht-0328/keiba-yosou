"""入口 H13: 長い表（2017年〜2026年9月）と短い表（〜2026年12月13日）の両方にある材料だけで、確定の市場の読み違いを学ぶモデル（1着・3着以内）を作る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h13_residual_common.py

- 学ぶのは長い表。3回に分けて学び直す（当てる年の2年前までで学習・前の年で止めどきを決める・その年に当てる）。学習の値は H09 と同じ。
- 2026年のモデルは、短い表の 2026年10月〜12月13日の馬にも当てる（長い表に無い期間）。
- 表のつなぎ方（両方にある列だけ・値の食い違う列は外す）は ``common_table.py``。
3連単での確かめは ``h11_residual_trifecta.py`` が読む。
出るもの（Git 対象外）: ``cache/H13-市場の残りの倍率.parquet`` と ``reports/帯狙い/2027検証/研究/H13-両方の表にある材料のモデル.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST, common_table  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402

_TEST_YEARS = (2024, 2025, 2026)
_TARGETS = (("g_win", "won", "q_final"), ("g_top3", "placed", "top3_final"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    horses, features, dropped = common_table()
    columns = list(features.columns)
    usable = horses["q_final"].notna().to_numpy()
    year = horses["date"].dt.year.to_numpy()
    notes = []
    for column, label, base in _TARGETS:
        horses[column] = np.nan
        start = logit(horses[base].to_numpy())
        for test_year in _TEST_YEARS:
            train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
            horses.loc[test, column], rounds = ResidualTrainer().fit_predict(features, horses[label].to_numpy(), start, train, valid, test)
            notes.append({"目的": label, "当てる年": test_year, "学習の行": int(train.sum()), "止めどきの行": int(valid.sum()), "当てる行": int(test.sum()), "木の数": rounds})
            print(notes[-1], flush=True)
    scored = horses[horses["g_win"].notna()].reset_index(drop=True)
    scored.to_parquet(CACHE / "H13-市場の残りの倍率.parquet", index=False)
    text = ["# H13 両方の表にある材料だけで、長い表から学ぶモデル（1着・3着以内）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"材料の数: {len(columns)}。値が食い違うので外した列: {dropped}。", "", pd.DataFrame(notes).to_markdown(index=False), "",
            "## 勝ち馬に付けていた確率の対数の、確定の単勝の市場そのままとの差（1着の倍率そのまま。レースごと）", "", pd.DataFrame(_win_gains(scored)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H13-両方の表にある材料のモデル.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _win_gains(scored: pd.DataFrame) -> list[dict[str, object]]:
    raw = 1.0 / (1.0 + np.exp(-(logit(scored["q_final"].to_numpy()) + scored["g_win"].to_numpy())))
    probability = raw / pd.Series(raw).groupby(scored["race_id"].to_numpy()).transform("sum").to_numpy()
    one_winner = scored.groupby("race_id")["won"].transform("sum").to_numpy() == 1
    won = scored["won"].to_numpy() & one_winner & scored["q_final"].notna().to_numpy()
    gain = np.log(probability[won]) - np.log(scored["q_final"].to_numpy()[won])
    days, years = scored["date"].to_numpy()[won], scored["date"].dt.year.to_numpy()[won]
    early = days < EXTRA_FIRST
    rows = [{"期間": "合計", **_rounded(day_mean_interval(gain, days))}]
    rows += [{"期間": str(value), **_rounded(day_mean_interval(gain[years == value], days[years == value]))} for value in _TEST_YEARS]
    rows.append({"期間": "2025年1月〜2026年9月（H09 と同じ期間）", **_rounded(day_mean_interval(gain[(years >= 2025) & early], days[(years >= 2025) & early]))})
    rows.append({"期間": "2026年10月〜12月13日（短い表の行）", **_rounded(day_mean_interval(gain[~early], days[~early]))})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
