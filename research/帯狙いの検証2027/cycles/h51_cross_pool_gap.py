"""入口 H51（診断）: 確定の3連単の板が言う1着の確率と、確定の単勝の市場の確率の差が、勝ち馬を当てる情報を持つかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h51_cross_pool_gap.py

- 板が言う1着の確率 = その馬を1着に置いた組の市場の確率の合計。板が言う3着以内の確率 = その馬を含む組の合計。
- 1着の段: 確率 ∝ 単勝の市場^w × exp(b × log(板が言う1着の確率 ÷ 単勝の市場))。重みは前の年までで決める。
- 3着以内の段: 3着以内の確率のロジット = c + a × 単勝から Harville で出した確率のロジット + b ×（板が言う確率のロジット − Harville のロジット）。
- 確定の値どうしの比べなので、買い方ではない（予想を足さずに、市場の中の食い違いだけを読む道の下見）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H51-券種どうしの食い違い.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import refresh_market  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import MULTIPLIERS  # noqa: E402
from 帯狙いの検証2027.cycles.harville_top3 import harville_top3  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import period_names  # noqa: E402

YEARS = tuple(range(2020, 2027))
_MAX_NO = 18
_FLOOR = 1e-6
_PERIODS = ("確かめる", "探す")
#: 1着の段の形（名前 → 足す材料）。
WIN_FORMS = {"単勝の市場の指数だけ": [], "＋ 3連単の板との差": ["gap1"]}
PLACE_FORMS = {"Harville の当てはめ直しだけ": [], "＋ 3連単の板との差": ["gap3"]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = board_horses()
    win, win_weights = forward_win(horses)
    place, place_weights = forward_place(horses)
    text = ["# H51 券種どうしの食い違い（確定の3連単の板と単勝の市場）", "", "JV-Data 由来の値を含むため Git の対象外。診断（検定の数に入れない）。", "",
            f"馬: {len(horses):,}（{horses['race_id'].nunique():,}レース・{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。", "",
            "## 1着の段: 勝ち馬の対数の確率の、確定の単勝の市場との差（レースごと）", "", pd.DataFrame(win_rows(horses, win)).to_markdown(index=False), "",
            "## 1着の段: 年ごとに決めた重み（単勝の市場の指数・板との差）", "", pd.DataFrame(win_weights).T.to_markdown(), "",
            "## 3着以内の段: 馬ごとの対数の尤度の、単勝から Harville で出した確率との差（レースごとの合計の平均）", "", pd.DataFrame(place_rows(horses, place)).to_markdown(index=False), "",
            "## 3着以内の段: 年ごとに決めた重み（切片・Harville の指数・板との差）", "", pd.DataFrame(place_weights).T.to_markdown(), "",
            "## 板が言う確率 ÷ 単勝の市場の確率（人気の帯ごとの平均。確かめる期間）", "", pd.DataFrame(band_rows(horses)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H51-券種どうしの食い違い.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def board_horses() -> pd.DataFrame:
    """馬の表（race_id・date・no・won・placed・q_final）に、板が言う1着の確率 board1・3着以内の確率 board3・Harville の3着以内 harville3 と、差 gap1・gap3 を付ける。

    板が全部の馬にあるレースだけ（どれかの馬の組が板に無いレースは入れない）。
    """
    base = refresh_market(pd.read_parquet(CACHE / MULTIPLIERS, columns=["race_id", "date", "no"]))[["race_id", "date", "no", "won", "placed", "q_final"]]
    cache = ComboYearCache(COMBOS, CACHE)
    boards = pd.concat([implied_shares(cache.load(year)) for year in YEARS], ignore_index=True)
    frame = complete_races(base.merge(boards, on=["race_id", "no"], how="left"), ["q_final", "board1", "board3"])
    frame["harville3"] = frame.groupby("race_id", sort=False)["q_final"].transform(lambda win: harville_top3(win.to_numpy()))
    frame["gap1"] = np.log(frame["board1"] / frame["q_final"])
    frame["gap3"] = _logit(frame["board3"].to_numpy()) - _logit(frame["harville3"].to_numpy())
    frame["year"] = frame["date"].dt.year
    frame["period"] = period_names(frame["date"])
    return frame


def implied_shares(combos: ComboYear) -> pd.DataFrame:
    """3連単の板（``combos.q``。レースで合計 1）から、馬ごとの board1（1着に置いた組の合計）・board3（その馬を含む組の合計）。列: race_id・no・board1・board3。"""
    race, numbers = combos.race_of_row(), combos.h.astype(np.int64)
    first, top3 = np.zeros((combos.race_count, _MAX_NO + 1)), np.zeros((combos.race_count, _MAX_NO + 1))
    np.add.at(first, (race, numbers[:, 0]), combos.q)
    for place in range(3):
        np.add.at(top3, (race, numbers[:, place]), combos.q)
    at_race, at_no = np.nonzero(first > 0)
    return pd.DataFrame({"race_id": combos.rids.astype(str)[at_race], "no": at_no, "board1": first[at_race, at_no], "board3": np.clip(top3[at_race, at_no], _FLOOR, 1.0 - _FLOOR)})


def forward_win(horses: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[int, list[float]]]:
    """形の名前 → 前の年までの重みで当てた1着の確率（当てていない年は NaN）と、年 → 主な形の重み。"""
    race, year, won = horses["race_id"].to_numpy(), horses["year"].to_numpy(), horses["won"].to_numpy()
    out, fitted = {}, {}
    for name, columns in WIN_FORMS.items():
        features = np.column_stack([np.log(horses["q_final"].to_numpy()), *[horses[column].to_numpy() for column in columns]])
        probability = np.full(len(horses), np.nan)
        for target in YEARS[1:]:
            train, test = year < target, year == target
            weights = ConditionalLogit().fit(features[train], won[train], race_starts(race[train]), np.append(1.0, np.zeros(len(columns))))
            probability[test] = ConditionalLogit.probability(features[test], weights, race_starts(race[test]))
            if columns:
                fitted[target] = [round(float(value), 3) for value in weights]
        out[name] = probability
    return out, fitted


def forward_place(horses: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[int, list[float]]]:
    """形の名前 → 前の年までの重みで当てた3着以内の確率と、年 → 主な形の重み（切片・Harville の指数・板との差）。"""
    year, placed = horses["year"].to_numpy(), horses["placed"].to_numpy().astype(float)
    base = _logit(horses["harville3"].to_numpy())
    out, fitted = {}, {}
    for name, columns in PLACE_FORMS.items():
        features = np.column_stack([np.ones(len(horses)), base, *[horses[column].to_numpy() for column in columns]])
        probability = np.full(len(horses), np.nan)
        for target in YEARS[1:]:
            train, test = year < target, year == target
            weights = fit_logistic(features[train], placed[train], np.append([0.0, 1.0], np.zeros(len(columns))))
            probability[test] = 1.0 / (1.0 + np.exp(-(features[test] @ weights)))
            if columns:
                fitted[target] = [round(float(value), 3) for value in weights]
        out[name] = probability
    return out, fitted


def fit_logistic(features: np.ndarray, hit: np.ndarray, start: np.ndarray) -> np.ndarray:
    """当たり外れのロジスティック回帰の重み（対数の尤度を最大にする）。"""
    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        score = features @ weights
        probability = 1.0 / (1.0 + np.exp(-score))
        return float(np.mean(np.logaddexp(0.0, score) - hit * score)), features.T @ (probability - hit) / len(hit)

    return minimize(loss, start, jac=True, method="L-BFGS-B").x


def win_rows(horses: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    won = horses["won"].to_numpy()
    base = chosen["単勝の市場の指数だけ"]
    for period in _PERIODS:
        keep = won & (horses["period"] == period).to_numpy()
        days, market = horses["date"].to_numpy()[keep], np.log(horses["q_final"].to_numpy()[keep])
        for name, probability in chosen.items():
            gain = day_mean_interval(np.log(probability[keep]) - market, days)
            gap = day_mean_interval(np.log(probability[keep]) - np.log(base[keep]), days)
            rows.append({"期間": period, "形": name, "レース": gain["レース"], "単勝の市場との差": round(gain["平均"], 5), "指数だけの形との差": round(gap["平均"], 5),
                         "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
    return rows


def place_rows(horses: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    placed = horses["placed"].to_numpy().astype(float)
    harville = np.clip(horses["harville3"].to_numpy(), _FLOOR, 1.0 - _FLOOR)
    base = chosen["Harville の当てはめ直しだけ"]
    for period in _PERIODS:
        keep = (horses["period"] == period).to_numpy()
        part = horses[keep]
        days = part.groupby("race_id", sort=False)["date"].first().to_numpy()
        for name, probability in chosen.items():
            gain = _race_sum(_log_likelihood(probability[keep], placed[keep]) - _log_likelihood(harville[keep], placed[keep]), part)
            gap = _race_sum(_log_likelihood(probability[keep], placed[keep]) - _log_likelihood(base[keep], placed[keep]), part)
            one, other = day_mean_interval(gain, days), day_mean_interval(gap, days)
            rows.append({"期間": period, "形": name, "レース": one["レース"], "Harville との差": round(one["平均"], 5), "当てはめ直しだけの形との差": round(other["平均"], 5),
                         "90%の幅（下）": round(other["90%の幅（下）"], 5), "90%の幅（上）": round(other["90%の幅（上）"], 5), "片側のp": round(other["片側のp"], 5)})
    return rows


def band_rows(horses: pd.DataFrame) -> list[dict[str, object]]:
    part = horses[horses["period"] == "確かめる"]
    rank = part.groupby("race_id", sort=False)["q_final"].rank(ascending=False, method="first")
    rows = []
    for name, (low, high) in {"1番人気": (1, 1), "2〜3番人気": (2, 3), "4〜6番人気": (4, 6), "7〜10番人気": (7, 10), "11番人気から下": (11, 99)}.items():
        band = part[rank.between(low, high)]
        rows.append({"帯": name, "馬": len(band), "1着: 板 ÷ 単勝": round(float((band["board1"] / band["q_final"]).mean()), 4), "勝った割合 ÷ 単勝の市場": round(float(band["won"].mean() / band["q_final"].mean()), 4),
                     "勝った割合 ÷ 板": round(float(band["won"].mean() / band["board1"].mean()), 4), "3着以内: 板 ÷ Harville": round(float((band["board3"] / band["harville3"]).mean()), 4),
                     "3着以内の割合 ÷ Harville": round(float(band["placed"].mean() / band["harville3"].mean()), 4), "3着以内の割合 ÷ 板": round(float(band["placed"].mean() / band["board3"].mean()), 4)})
    return rows


def _race_sum(values: np.ndarray, part: pd.DataFrame) -> np.ndarray:
    return pd.Series(values).groupby(part["race_id"].to_numpy(), sort=False).sum().to_numpy()


def _log_likelihood(probability: np.ndarray, hit: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, _FLOOR, 1.0 - _FLOOR)
    return hit * np.log(clipped) + (1.0 - hit) * np.log(1.0 - clipped)


def _logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, _FLOOR, 1.0 - _FLOOR)
    return np.log(clipped / (1.0 - clipped))


if __name__ == "__main__":
    main()
