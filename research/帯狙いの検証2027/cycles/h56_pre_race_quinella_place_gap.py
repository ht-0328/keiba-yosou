"""入口 H56: 発走 10分前の馬連・複勝の板と単勝の市場の差が、確定の単勝の市場に足しても勝ち馬を当てるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h56_pre_race_quinella_place_gap.py

- 差 = 本番の材料の「馬連から見た2着以内率と単勝の比（log）」「複勝から見た3着以内率と単勝の比（log）」。
- 発走前の値があるのは 2025年9月6日から（それより前の行と、断面の無いレースは、表の「発走前」の列にも確定の値が入っている）。
  発走前の値のあるレースだけを使い、前の期間で重みを決めて後の期間（3か月ずつ。H07 と同じ区切り）に当てる。
- 診断として、同じ比を確定の板から作った値で、長い期間（年ごとに前の年までで重みを決める）でも数える（買い方ではない）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H56-発走前の馬連と複勝の食い違い.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import pre_race_horses  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import period_names  # noqa: E402

QUINELLA, PLACE = "馬連から見た2着以内率と単勝の比（log）", "複勝から見た3着以内率と単勝の比（log）"
FINAL = "（確定）"
#: 発走前の値で当てる期間の区切り（H07 と同じ）と、重みを決めるのに要るレースの数。
TEST_STARTS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2027-01-01")
_MIN_TRAIN_RACES = 300
#: 確定の板の診断で当てる年（表は 2021年8月から。2022年は 2021年の5か月で重みを決める）。
TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
#: 形の名前 →（材料の列, 比べる相手の形）。先頭の材料は、出発点の確率の対数。
PRE_FORMS = {
    "確定の単勝の指数だけ": (["log_final"], None),
    "確定の単勝 ＋ 発走前の2つの比": (["log_final", QUINELLA, PLACE], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 発走前の馬連の比": (["log_final", QUINELLA], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 発走前の複勝の比": (["log_final", PLACE], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 点数": (["log_final", "s1"], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 点数 ＋ 発走前の2つの比": (["log_final", "s1", QUINELLA, PLACE], "確定の単勝 ＋ 点数"),
    "10分前の単勝の指数だけ": (["log_10"], None),
    "10分前の単勝 ＋ 発走前の2つの比": (["log_10", QUINELLA, PLACE], "10分前の単勝の指数だけ"),
    "（診断）確定の単勝 ＋ 確定の板の2つの比": (["log_final", QUINELLA + FINAL, PLACE + FINAL], "確定の単勝の指数だけ"),
}
MAIN = "確定の単勝 ＋ 発走前の2つの比"
FINAL_FORMS = {
    "確定の単勝の指数だけ": (["log_final"], None),
    "確定の単勝 ＋ 確定の板の2つの比": (["log_final", QUINELLA + FINAL, PLACE + FINAL], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 点数": (["log_final", "s1"], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 点数 ＋ 確定の板の2つの比": (["log_final", "s1", QUINELLA + FINAL, PLACE + FINAL], "確定の単勝 ＋ 点数"),
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = gap_horses()
    early = horses[horses["発走前の値がある"]].reset_index(drop=True)
    chosen, weights = forward_forms(early, PRE_FORMS, period_folds(early["date"].to_numpy(), early["race_id"].to_numpy()))
    tested = np.isfinite(chosen[MAIN])
    part = early[tested].reset_index(drop=True)
    long_chosen, long_weights = forward_forms(horses, FINAL_FORMS, year_folds(horses["date"].dt.year.to_numpy()))
    text = ["# H56 発走前の馬連・複勝の板と単勝の食い違い", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"表の馬: {len(horses):,}（{horses['race_id'].nunique():,}レース・{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。"
            f"発走前の値のあるレース: {early['race_id'].nunique():,}（{early['date'].min():%Y-%m-%d}〜{early['date'].max():%Y-%m-%d}）。当てたレース: {part['race_id'].nunique():,}（{part['date'].min():%Y-%m-%d}〜）。", "",
            "# 発走前の値（買う時刻に見える板）", "", "## 勝ち馬の対数の確率（比べる相手の形との差。レースごと）", "",
            pd.DataFrame(gain_rows(part, {name: values[tested] for name, values in chosen.items()}, PRE_FORMS, "全部")).to_markdown(index=False), "",
            "## 決めた重み（期間ごと。先頭は出発点の指数）", "", _weights_table(weights), "",
            "# 確定の板の値（診断。買い方ではない）", "", "## 勝ち馬の対数の確率（比べる相手の形との差。レースごと）", "",
            pd.DataFrame([row for period in ("確かめる", "探す", "1回見た") for row in gain_rows(horses[(horses["period"] == period).to_numpy() & np.isfinite(long_chosen["確定の単勝 ＋ 点数"])],
                                                                                     {name: values[(horses["period"] == period).to_numpy() & np.isfinite(long_chosen["確定の単勝 ＋ 点数"])] for name, values in long_chosen.items()},
                                                                                     FINAL_FORMS, period)]).to_markdown(index=False), "",
            "## 決めた重み（年ごと）", "", _weights_table(long_weights), "",
            "## 発走前の値と確定の値の関係（発走前の値のあるレースの馬）", "", pd.DataFrame(relations(early)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H56-発走前の馬連と複勝の食い違い.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def gap_horses() -> pd.DataFrame:
    """馬連・複勝の比と点数が全部の馬でそろったレースの馬の表。列: race_id・date・no・won・q_final・q10・period・発走前の値がある と、材料（log_final・log_10・s1・比の4つ）。

    「発走前の値がある」= そのレースのどれかの馬で、発走前の列の値が確定の列の値と違う（断面の無いレースは、発走前の列にも確定の値が入っている）。
    """
    ratios = [QUINELLA, PLACE, QUINELLA + FINAL, PLACE + FINAL]
    horses = pre_race_horses([QUINELLA, PLACE]).merge(stage_scores()[["race_id", "no", "s1"]], on=["race_id", "no"], how="left")
    inverse = 1.0 / horses["win10"].where(horses["win10"] > 0)
    horses["q10"] = inverse / inverse.groupby(horses["race_id"]).transform("sum")
    horses = complete_races(horses, ["q_final", "q10", "s1", *ratios])
    differs = ~np.isclose(horses[QUINELLA].to_numpy(), horses[QUINELLA + FINAL].to_numpy()) | ~np.isclose(horses["win10"].to_numpy(), horses["final_odds"].to_numpy())
    horses["発走前の値がある"] = pd.Series(differs).groupby(horses["race_id"].to_numpy(), sort=False).transform("any").to_numpy()
    horses["period"] = period_names(horses["date"])
    return horses.assign(log_final=np.log(horses["q_final"]), log_10=np.log(horses["q10"]))


def period_folds(date: np.ndarray, race: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """（当てる期間の最初の日, 重みを決める行, 当てる行）。重みを決めるレースが足りない期間は入れない。"""
    folds = []
    for first, last in zip(TEST_STARTS[:-1], TEST_STARTS[1:]):
        train, test = date < np.datetime64(first), (date >= np.datetime64(first)) & (date < np.datetime64(last))
        if len(np.unique(race[train])) >= _MIN_TRAIN_RACES and test.any():
            folds.append((first, train, test))
    return folds


def year_folds(year: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [(str(target), year < target, year == target) for target in TEST_YEARS]


def forward_forms(horses: pd.DataFrame, forms: dict[str, tuple[list[str], str | None]], folds: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """形の名前 → 前の期間の重みで当てた確率（当てていない行は NaN）と、形の名前 → 期間ごとの重み。"""
    race, won = horses["race_id"].to_numpy(), horses["won"].to_numpy()
    chosen, fitted = {}, {}
    for name, (columns, _) in forms.items():
        features = horses[columns].to_numpy(dtype=np.float64)
        probability, weights = np.full(len(horses), np.nan), {}
        for label, train, test in folds:
            weights[label] = ConditionalLogit().fit(features[train], won[train], race_starts(race[train]), np.eye(len(columns))[0])
            probability[test] = ConditionalLogit.probability(features[test], weights[label], race_starts(race[test]))
        chosen[name], fitted[name] = probability, weights
    return chosen, fitted


def gain_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray], forms: dict[str, tuple[list[str], str | None]], period: str) -> list[dict[str, object]]:
    won = part["won"].to_numpy()
    days, market = part["date"].to_numpy()[won], np.log(part["q_final"].to_numpy()[won])
    rows = []
    for name, (_, against) in forms.items():
        own = np.log(chosen[name][won])
        row = {"期間": period, "形": name, "レース": int(won.sum()), "確定の単勝の市場との差": round(float(np.mean(own - market)), 5)}
        if against is not None:
            gap = day_mean_interval(own - np.log(chosen[against][won]), days)
            row.update({"相手との差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
        rows.append(row)
    return rows


def relations(horses: pd.DataFrame) -> list[dict[str, object]]:
    """比ごとの、発走前の値と確定の値の相関・点数との相関・10分前から確定への単勝の動きとの相関。"""
    move = np.log(horses["q_final"] / horses["q10"]).to_numpy()
    rows = []
    for name in (QUINELLA, PLACE):
        before, final = horses[name].to_numpy(), horses[name + FINAL].to_numpy()
        rows.append({"比": name, "発走前と確定の相関": round(float(np.corrcoef(before, final)[0, 1]), 3), "発走前の値と点数 s1 の相関": round(float(np.corrcoef(before, horses["s1"])[0, 1]), 3),
                     "確定の値と点数 s1 の相関": round(float(np.corrcoef(final, horses["s1"])[0, 1]), 3), "発走前の値と、10分前 → 確定の単勝の動きの相関": round(float(np.corrcoef(before, move)[0, 1]), 3),
                     "発走前の標準偏差": round(float(np.std(before)), 3), "確定の標準偏差": round(float(np.std(final)), 3)})
    return rows


def _weights_table(weights: dict[str, dict[str, np.ndarray]]) -> str:
    return pd.DataFrame({name: {label: str(np.round(value, 3).tolist()) for label, value in values.items()} for name, values in weights.items()}).T.to_markdown()


if __name__ == "__main__":
    main()
