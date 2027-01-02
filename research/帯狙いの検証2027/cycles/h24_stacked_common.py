"""入口 H24: 5つの系統のモデルを重ねた点数が、形を選ぶのに使っていない期間（2026年10月〜12月13日）でも効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h24_stacked_common.py

- 系統のモデルは、長い表から、短い表にもある材料だけで学ぶ（``common_table.py``。値の食い違う指数の列は外れる）。学習の値は H09 と同じ。
- 重ねる重みは 2021年〜2026年9月で決めて固定し、2026年10月〜12月13日（短い表の行）に当てる。この期間は1回だけ数える。
- 比べる相手は、同じ材料の「全部の材料のモデル」（H13 の倍率。先に ``h13_residual_common.py`` を動かしておく）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H24-重ねた点数を新しい期間で確かめる.md`` と、
系統ごとの倍率（``cache/H24-系統ごとの倍率（共通の材料）.parquet``）・馬ごとの点数（``cache/H24-重ねた点数（共通の材料）.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST, common_table, refresh_market  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit, race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.h19_divergence_and_gain import VALUE_LINE, value_rows  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, logit  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, family_columns  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_rows  # noqa: E402

#: 系統のモデルを当てる年と、重ねる重みを年ごとに決めて当てる年（古い期間の確かめ）。
_MODEL_YEARS, _FORWARD_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026), (2021, 2022, 2023, 2024, 2025, 2026)
MULTIPLIERS, SCORES = "H24-系統ごとの倍率（共通の材料）.parquet", "H24-重ねた点数（共通の材料）.parquet"
_SINGLE = "H13-市場の残りの倍率.parquet"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    columns = [f"g_{family}" for family in FAMILIES]
    frame = complete_races(_multipliers(), ["q_final", *columns])
    frame["year"] = frame["date"].dt.year
    late = frame["date"].to_numpy() >= EXTRA_FIRST
    market, won, race_ids = np.log(frame["q_final"].to_numpy()), frame["won"].to_numpy(), frame["race_id"].to_numpy()
    stacked = np.column_stack([market, frame[columns].to_numpy()])
    fit = ~late & (frame["year"].to_numpy() >= _FORWARD_YEARS[0])
    weights = ConditionalLogit().fit(stacked[fit], won[fit], race_starts(race_ids[fit]), np.append(1.0, np.zeros(len(columns))))
    forward = forward_fit(stacked[~late], won[~late], race_ids[~late], frame["year"].to_numpy()[~late], _FORWARD_YEARS)
    probability = np.full(len(frame), np.nan)
    probability[~late] = forward.probability
    probability[late] = ConditionalLogit.probability(stacked[late], weights, race_starts(race_ids[late]))
    extra = np.full(len(frame), np.nan)
    extra[~late] = forward.extra
    extra[late] = stacked[late][:, 1:] @ weights[1:]
    races = race_table(frame, probability)
    new = races[races["date"] >= pd.Timestamp(EXTRA_FIRST)]
    single = _single_gain(frame, late)
    both = new.merge(single, on="race_id", how="inner")
    old = races[races["date"] < pd.Timestamp(EXTRA_FIRST)].reset_index(drop=True)
    above = (frame[columns].to_numpy() > 0).sum(axis=1)
    ratio = probability / frame["q_final"].to_numpy()
    frame.assign(e_stack=extra).loc[np.isfinite(extra), ["race_id", "date", "no", "e_stack"]].to_parquet(CACHE / SCORES, index=False)
    text = ["# H24 5つの系統のモデルを重ねた点数を、形を選ぶのに使っていない期間で確かめる", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"固定した重み（市場・{'・'.join(FAMILIES)}）: {[round(float(value), 2) for value in weights]}", "",
            "## 1. 主な指標: 2026年10月〜12月13日の、勝ち馬の対数の確率の、確定の市場そのままとの差", "",
            pd.DataFrame([{"形": "5つの系統を重ねる", **_rounded(day_mean_interval(new["実際"].to_numpy(), new["date"].to_numpy()))},
                          {"形": "全部の材料のモデル1つ（H13）", **_rounded(day_mean_interval(both["single"].to_numpy(), both["date"].to_numpy()))},
                          {"形": "差（重ねる − 1つ。同じレース）", **_rounded(day_mean_interval((both["実際"] - both["single"]).to_numpy(), both["date"].to_numpy()))}]).to_markdown(index=False), "",
            "## 2. 古い期間（重みを前の年までで決めて次の年に当てる。短い表にもある材料だけのモデル）", "", pd.DataFrame(_year_rows(races[races["date"] < pd.Timestamp(EXTRA_FIRST)])).to_markdown(index=False), "",
            "## 3. 2026年10月〜12月13日を、見込みの上積みの高い順に絞った段ごと", "", pd.DataFrame(tier_rows(new.reset_index(drop=True), new["見込み"].to_numpy(), "見込み", "実際")).to_markdown(index=False), "",
            f"## 4. 2026年10月〜12月13日の、合わせた確率 ÷ 市場 が {VALUE_LINE} 以上の馬（確定オッズで 100円ずつ。上を向いた系統の数ごと）", "",
            pd.DataFrame(_count_rows(frame, probability, {"全部": late & (ratio >= VALUE_LINE), "4つ以上": late & (ratio >= VALUE_LINE) & (above >= 4),
                                                       "5つ": late & (ratio >= VALUE_LINE) & (above == 5)})).to_markdown(index=False), "",
            f"## 5. 古い期間（2021年〜2026年9月）の、合わせた確率 ÷ 市場 が {VALUE_LINE} 以上の馬（上を向いた系統の数ごと）", "",
            pd.DataFrame(_count_rows(frame, probability, {str(count): ~late & (ratio >= VALUE_LINE) & (above == count) for count in range(len(columns) + 1)})).to_markdown(index=False), "",
            "## 6. 古い期間を、見込みの上積みの高い順に絞った段ごと", "", pd.DataFrame(tier_rows(old, old["見込み"].to_numpy(), "見込み", "実際")).to_markdown(index=False), "",
            f"## 7. 古い期間の段ごとの、合わせた確率 ÷ 市場 が {VALUE_LINE} 以上の馬を確定オッズで 100円ずつ買ったとき", "",
            pd.DataFrame(value_rows(frame, probability, old)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H24-重ねた点数を新しい期間で確かめる.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _multipliers() -> pd.DataFrame:
    """系統ごとの倍率（馬ごと）。とっておいた表があれば読み、無ければ学び直して作る。"""
    path = CACHE / MULTIPLIERS
    if path.exists():
        return refresh_market(pd.read_parquet(path))
    full_speed()
    horses, features, _ = common_table()
    usable = horses["q_final"].notna().to_numpy()
    start, label, year = logit(horses["q_final"].to_numpy()), horses["won"].to_numpy(), horses["date"].dt.year.to_numpy()
    for family, columns in family_columns(list(features.columns)).items():
        horses[f"g_{family}"] = np.nan
        part = features[columns]
        for test_year in _MODEL_YEARS:
            train, valid, test = usable & (year <= test_year - 2), usable & (year == test_year - 1), usable & (year == test_year)
            horses.loc[test, f"g_{family}"], rounds = ResidualTrainer().fit_predict(part, label, start, train, valid, test)
            print({"モデル": family, "材料の数": len(columns), "当てる年": test_year, "木の数": rounds}, flush=True)
    horses = horses[horses[f"g_{FAMILIES[0]}"].notna()].reset_index(drop=True)
    horses.to_parquet(path, index=False)
    return horses


def _single_gain(frame: pd.DataFrame, late: np.ndarray) -> pd.DataFrame:
    """全部の材料のモデル1つ（H13）を、同じやり方（古い期間で重みを決めて固定）で新しい期間に当てたときの、レースごとの上積み。"""
    single = pd.read_parquet(CACHE / _SINGLE, columns=["race_id", "no", "g_win"])
    joined = frame[["race_id", "date", "year", "no", "won", "q_final"]].merge(single, on=["race_id", "no"], how="left")
    known = joined.groupby("race_id", sort=False)["g_win"].transform(lambda values: values.notna().all()).to_numpy()
    features = np.column_stack([np.log(joined["q_final"].to_numpy()), joined["g_win"].to_numpy()])
    fit, test = known & ~late, known & late
    weights = ConditionalLogit().fit(features[fit], joined["won"].to_numpy()[fit], race_starts(joined["race_id"].to_numpy()[fit]), np.array([1.0, 0.0]))
    probability = np.full(len(joined), np.nan)
    probability[test] = ConditionalLogit.probability(features[test], weights, race_starts(joined["race_id"].to_numpy()[test]))
    table = race_table(joined, probability)
    return table[["race_id", "実際"]].rename(columns={"実際": "single"})


def _year_rows(races: pd.DataFrame) -> list[dict[str, object]]:
    rows = [{"年": "合計", **_rounded(day_mean_interval(races["実際"].to_numpy(), races["date"].to_numpy()))}]
    for year, part in races.groupby("year"):
        rows.append({"年": str(year), **_rounded(day_mean_interval(part["実際"].to_numpy(), part["date"].to_numpy()))})
    return rows


def _count_rows(frame: pd.DataFrame, probability: np.ndarray, groups: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """``groups``（名前 → 馬の行の印）ごとの、単勝を確定オッズで 100円ずつ買ったときの成績。"""
    rows = []
    for name, mask in groups.items():
        chosen = frame[mask]
        if chosen.empty:
            continue
        pay = np.where(chosen["won"], chosen["final_odds"], 0.0)
        interval = day_ratio_interval(pay, np.ones(len(chosen)), chosen["date"].to_numpy())
        rows.append({"上を向いた系統の数": name, "頭": len(chosen), "的中": int(chosen["won"].sum()), "市場の見込み": round(float(chosen["q_final"].sum()), 1),
                     "合わせた確率の見込み": round(float(probability[mask].sum()), 1), "回収率": round(interval["比"], 3),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
