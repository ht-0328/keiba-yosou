"""入口 H30・H31: 絞った段で見込みが高すぎる原因を切り分け、不確かさで点数の信頼度が変わるかを見る（馬の単位・単勝の市場）。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h30_overconfidence.py

- H30: 学習のレースを半分ずつに分けて学んだ2組（A・B）の点数で、片方で選び、もう片方で見込みを出す（選ぶのに使った誤りが見込みに入らない）。
- H31: 不確かさ u（半分ずつのモデルの食い違い・前の年の版との食い違い・系統の間の散らばり）で、点数の重みを変える形を確かめる。
- 先に ``h27_family_variants.py`` を動かしておく。表は、探す期間と確かめる期間に分けて出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H30-見込みが高すぎる原因と不確かさ.md`` と、馬ごとの表（``cache/H30-半分ずつの点数と不確かさ.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import EXTRA_FIRST  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table  # noqa: E402
from 帯狙いの検証2027.cycles.signal_families import FAMILIES  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, PERIODS, variant_horses, with_scores  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_score import FORWARD_YEARS, stack_forward  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_masks  # noqa: E402

FILE = "H30-半分ずつの点数と不確かさ.parquet"
#: 不確かさの名前（登録した3つ ＋ 診断1つ）。
UNCERTAINTIES = ("半分ずつの食い違い", "前の年の版との食い違い", "系統の間の散らばり", "下を向いた系統の数（診断）")
_SHOWN = ("探す", "確かめる")
_DRAWS, _SEED, _MAIN_TIER = 4000, 20270101, 0.02
_SCORE_EDGES = (-np.inf, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.45, np.inf)
_ODDS_EDGES = (0.0, 5.0, 15.0, 50.0, np.inf)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = scored()
    text = ["# H30・H31 見込みが高すぎる原因と、不確かさ", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for name in _SHOWN:
        part = frame[frame["period"] == name].reset_index(drop=True)
        text += [f"# 期間: {name}", "",
                 "## 1. 全部のデータのモデル: 見込みの上積みの高い順に絞った段ごとの、実際 ÷ 自分の見込み", "", pd.DataFrame(_tier_rows(part, "p", "p", "p")).to_markdown(index=False), "",
                 "## 2. 半分ずつのモデル: A で選び、A 自身の見込みと B の見込みで比べる（H30）", "", pd.DataFrame(_tier_rows(part, "pA", "pA", "pB")).to_markdown(index=False), "",
                 "## 2'. 逆向き: B で選び、B 自身の見込みと A の見込みで比べる", "", pd.DataFrame(_tier_rows(part, "pB", "pB", "pA")).to_markdown(index=False), "",
                 f"## 3. 主な指標（H30）: 上位 {_MAIN_TIER:.0%} のレースで、実際 ÷ 見込み の 1 からの離れ方（別の組の見込み − 自分の見込み。負なら別の組のほうが合う）", "",
                 pd.DataFrame([_closeness(part, "pA", "pB"), _closeness(part, "pB", "pA")]).to_markdown(index=False), "",
                 "## 4. 馬の単位の合い方（全部のデータのモデル。点数の帯 × 確定の単勝オッズの帯。実際の倍率 ÷ 見込みの倍率）", "", _calibration(part), "",
                 "## 5. 絞った段のレースの顔ぶれ（全部のデータのモデル）", "", pd.DataFrame(_profile_rows(part)).to_markdown(index=False), ""]
    text += ["# 年ごと（全部のデータのモデル。見込みの高すぎは、どの年に起きているか）", "", pd.DataFrame(_year_rows(frame)).to_markdown(index=False), ""]
    text += ["# H31: 不確かさで点数の重みを変える（[確定の単勝・点数・点数 × 不確かさ]。重みは前の年まで）", "", pd.DataFrame(_uncertainty_rows(frame)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H30-見込みが高すぎる原因と不確かさ.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def scored() -> pd.DataFrame:
    """馬の表に、半分ずつのモデルを重ねた確率（pA・pB）と点数（eA・eB）、不確かさを付ける。とっておく。"""
    halves = {half: [f"{half}_{family}" for family in FAMILIES] for half in "ab"}
    lagged = [f"lag_{family}" for family in FAMILIES]
    frame = with_scores(complete_races(variant_horses(), ["q_final", *G_COLUMNS, *halves["a"], *halves["b"]]), G_COLUMNS)
    for half, columns in halves.items():
        score = stack_forward(frame, columns)
        frame[f"p{half.upper()}"], frame[f"e{half.upper()}"] = score.probability, score.extra
    current = frame[G_COLUMNS].to_numpy()
    frame[UNCERTAINTIES[0]] = np.abs(frame[halves["a"]].to_numpy() - frame[halves["b"]].to_numpy()).mean(axis=1)
    frame[UNCERTAINTIES[1]] = np.abs(current - frame[lagged].to_numpy()).mean(axis=1)
    frame[UNCERTAINTIES[2]] = current.std(axis=1)
    frame[UNCERTAINTIES[3]] = len(FAMILIES) - frame["above"].to_numpy(dtype=float)
    frame[["race_id", "date", "no", "p", "e", "pA", "pB", "eA", "eB", *UNCERTAINTIES]].to_parquet(CACHE / FILE, index=False)
    return frame


def _race_values(part: pd.DataFrame, chooser: str, own: str, other: str) -> pd.DataFrame:
    """レースごとの、実際の上積み（chooser の確率）・自分の見込み・別の組の見込み。"""
    market = part["q_final"].to_numpy()
    ratio = np.log(np.maximum(part[chooser].to_numpy(), 1e-12) / market)
    table = pd.DataFrame({"race_id": part["race_id"].to_numpy(), "date": part["date"].to_numpy(), "year": part["year"].to_numpy(),
                          "actual": np.where(part["won"].to_numpy(), ratio, 0.0), "own": part[own].to_numpy() * ratio, "cross": part[other].to_numpy() * ratio})
    return table.groupby("race_id", sort=False).agg(date=("date", "first"), year=("year", "first"), actual=("actual", "sum"), own=("own", "sum"), cross=("cross", "sum")).reset_index()


def _tier_rows(part: pd.DataFrame, chooser: str, own: str, other: str) -> list[dict[str, object]]:
    races = _race_values(part, chooser, own, other)
    rows = []
    for share, kept in tier_masks(races["own"].to_numpy(), races["year"].to_numpy()).items():
        chosen = races[kept]
        interval = day_mean_interval(chosen["actual"].to_numpy(), chosen["date"].to_numpy())
        row = {"残す割合": share, "レース": len(chosen), "実際の上積み": round(interval["平均"], 5), "幅": f"{interval['90%の幅（下）']:+.5f}〜{interval['90%の幅（上）']:+.5f}",
               "自分の見込み": round(float(chosen["own"].mean()), 5), "実際 ÷ 自分の見込み": round(interval["平均"] / float(chosen["own"].mean()), 2)}
        if other != own:
            row.update({"別の組の見込み": round(float(chosen["cross"].mean()), 5), "実際 ÷ 別の組の見込み": round(interval["平均"] / float(chosen["cross"].mean()), 2)})
        rows.append(row)
    return rows


def _closeness(part: pd.DataFrame, chooser: str, other: str) -> dict[str, object]:
    """上位のレースで、|実際 ÷ 別の組の見込み − 1| − |実際 ÷ 自分の見込み − 1|。開催日を単位に引き直す。"""
    races = _race_values(part, chooser, chooser, other)
    chosen = races[tier_masks(races["own"].to_numpy(), races["year"].to_numpy())[_MAIN_TIER]]
    sums = chosen.groupby("date")[["actual", "own", "cross"]].sum().to_numpy()
    picks = np.random.default_rng(_SEED).integers(0, len(sums), size=(_DRAWS, len(sums)))
    drawn = sums[picks].sum(axis=1)
    gaps = np.abs(drawn[:, 0] / drawn[:, 2] - 1.0) - np.abs(drawn[:, 0] / drawn[:, 1] - 1.0)
    total = sums.sum(axis=0)
    return {"選ぶ組": chooser, "レース": len(chosen), "実際 ÷ 自分の見込み": round(total[0] / total[1], 2), "実際 ÷ 別の組の見込み": round(total[0] / total[2], 2),
            "離れ方の差": round(float(abs(total[0] / total[2] - 1.0) - abs(total[0] / total[1] - 1.0)), 3), "90%の幅（下）": round(float(np.percentile(gaps, 5)), 3),
            "90%の幅（上）": round(float(np.percentile(gaps, 95)), 3), "片側のp": round(float(max((gaps >= 0).mean(), 1.0 / _DRAWS)), 4)}


def _calibration(part: pd.DataFrame) -> str:
    """点数の帯 × オッズの帯ごとの「実際の倍率 ÷ 見込みの倍率」（= 的中 ÷ 点数の見込み）と頭数。"""
    score = np.searchsorted(np.asarray(_SCORE_EDGES[1:-1]), part["e"].to_numpy(), side="right")
    odds = np.searchsorted(np.asarray(_ODDS_EDGES[1:-1]), part["final_odds"].to_numpy(), side="right")
    rows = []
    for index in range(len(_SCORE_EDGES) - 1):
        row: dict[str, object] = {"点数の帯": f"{_SCORE_EDGES[index]}〜{_SCORE_EDGES[index + 1]}"}
        for band in range(len(_ODDS_EDGES) - 1):
            chosen = part[(score == index) & (odds == band)]
            expected = float(chosen["p"].sum())
            row[f"{_ODDS_EDGES[band]:.0f}〜{_ODDS_EDGES[band + 1]:.0f}倍"] = f"{chosen['won'].sum() / expected:.2f}（{len(chosen)}頭・見込み {expected:.0f}）" if expected >= 5 else "—"
        chosen = part[score == index]
        row["全部"] = f"{chosen['won'].sum() / max(float(chosen['p'].sum()), 1e-9):.2f}（{len(chosen)}頭）"
        rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def _profile_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """絞った段ごとの、レースの顔ぶれ（頭数・新馬と未勝利の割合・1番人気の市場の勝率・点数がいちばん高い馬の点数・不確かさ）。"""
    races = _race_values(part, "p", "p", "p")
    by_race = part.groupby("race_id", sort=False).agg(頭数=("no", "size"), クラス=("class_order", "first"), 人気馬の勝率=("q_final", "max"), 点数の最大=("e", "max"),
                                                    点数の散らばり=("e", "std"), 食い違い=(UNCERTAINTIES[0], "mean"), 系統の散らばり=(UNCERTAINTIES[2], "mean")).reset_index()
    joined = races.merge(by_race, on="race_id")
    rows = []
    for share, kept in tier_masks(joined["own"].to_numpy(), joined["year"].to_numpy()).items():
        chosen = joined[kept]
        rows.append({"残す割合": share, "レース": len(chosen), "頭数": round(float(chosen["頭数"].mean()), 1), "新馬・未勝利の割合": round(float((chosen["クラス"] <= 2).mean()), 2),
                     "1番人気の市場の勝率": round(float(chosen["人気馬の勝率"].mean()), 3), "点数の最大": round(float(chosen["点数の最大"].mean()), 3),
                     "点数の散らばり": round(float(chosen["点数の散らばり"].mean()), 3), "半分ずつの食い違い": round(float(chosen["食い違い"].mean()), 4),
                     "系統の間の散らばり": round(float(chosen["系統の散らばり"].mean()), 4)})
    return rows


def _year_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    """年ごとの、点数の散らばり・全部のレースと上位 10% のレースの 実際 ÷ 自分の見込み・点数の大きい馬の当たり方。"""
    rows = []
    for year, part in frame[np.isfinite(frame["p"].to_numpy())].groupby("year"):
        races = _race_values(part.reset_index(drop=True), "p", "p", "p")
        top = races[tier_masks(races["own"].to_numpy(), races["year"].to_numpy())[0.1]]
        high = part[part["e"] >= 0.3]
        rows.append({"年": int(year), "レース": len(races), "点数の散らばり": round(float(part["e"].std()), 3), "点数 0.3 以上の馬の割合": round(float((part["e"] >= 0.3).mean()), 4),
                     "実際の上積み": round(float(races["actual"].mean()), 5), "自分の見込み": round(float(races["own"].mean()), 5),
                     "実際 ÷ 見込み": round(float(races["actual"].mean() / races["own"].mean()), 2), "上位10%の実際": round(float(top["actual"].mean()), 5),
                     "上位10%の見込み": round(float(top["own"].mean()), 5), "上位10%の 実際 ÷ 見込み": round(float(top["actual"].mean() / top["own"].mean()), 2),
                     "点数 0.3 以上の馬の 的中 ÷ 点数の見込み": round(float(high["won"].sum() / max(float(high["p"].sum()), 1e-9)), 2)})
    return rows


def _uncertainty_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    """不確かさごとの、[市場・点数・点数 × 不確かさ] の形の、[市場・点数] の形との差（期間ごと）と、掛けた項の重み。"""
    old = frame[(frame["date"].to_numpy() < EXTRA_FIRST) & np.isfinite(frame["e"].to_numpy())].reset_index(drop=True)
    market, score = np.log(old["q_final"].to_numpy()), old["e"].to_numpy()
    won, race_ids, years, test_years = old["won"].to_numpy(), old["race_id"].to_numpy(), old["year"].to_numpy(), FORWARD_YEARS[1:]
    plain = race_table(old, forward_fit(np.column_stack([market, score]), won, race_ids, years, test_years).probability)
    scale = old["period"].to_numpy() == "探す"
    rows = []
    for name in UNCERTAINTIES:
        values = old[name].to_numpy()
        centered = np.nan_to_num((values - np.nanmean(values[scale])) / np.nanstd(values[scale]))
        forward = forward_fit(np.column_stack([market, score, score * centered]), won, race_ids, years, test_years)
        table = race_table(old, forward.probability)
        for period in _SHOWN:
            first, last = (pd.Timestamp(value) for value in PERIODS[period])
            keep = ((table["date"] >= first) & (table["date"] <= last)).to_numpy()
            gap = day_mean_interval((table["実際"] - plain["実際"]).to_numpy()[keep], table["date"].to_numpy()[keep])
            rows.append({"不確かさ": name, "期間": period, "レース": gap["レース"], "点数だけの形の上積み": round(float(plain["実際"].to_numpy()[keep].mean()), 5),
                         "差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 4),
                         "掛けた項の重み（年ごと）": str([round(float(weights[2]), 3) for weights in forward.weights.values()])})
    return rows


if __name__ == "__main__":
    main()
