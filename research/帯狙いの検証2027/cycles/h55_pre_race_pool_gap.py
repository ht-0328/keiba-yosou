"""入口 H55: 発走 10分前の3連単の板と 10分前の単勝の市場の差が、確定の単勝の市場に足しても勝ち馬を当てるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h55_pre_race_pool_gap.py

- 板が言う1着の確率 = その馬を1着に置いた組の、10分前のオッズの逆数の合計（レースで合計 1 にそろえる）。差 = log(板が言う1着の確率 ÷ 10分前の単勝の市場)。
- 形ごとに、前の期間で重みを決めて後の期間（3か月ずつ）に当てる。主な指標は「確定の単勝 ＋ 板との差」−「確定の単勝の指数だけ」。
- 買う時刻に見える板だけで作る（確定の値は、比べる相手と精算にだけ使う）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H55-買う時刻の券種どうしの食い違い.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, HORSES, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.decision_set import DecisionSet  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.horse_rows import horse_rows  # noqa: E402
from 帯狙いの検証2027.cycles.relearned_model_horses import RelearnedModelHorses  # noqa: E402

#: 当てる期間の区切り（H07 と同じ 3か月ずつ）と、重みを決めるのに要るレースの数。
TEST_STARTS = ("2026-07-01", "2026-10-01", "2027-01-01")
_MIN_TRAIN_RACES = 300
_MAX_NO = 18
_VALUE_LINE = 1.0
#: 形の名前 →（材料の列, 比べる相手の形）。先頭の材料は、出発点の確率の対数。
FORMS = {
    "確定の単勝の指数だけ": (["log_final"], None),
    "確定の単勝 ＋ 板との差": (["log_final", "gap10"], "確定の単勝の指数だけ"),
    "10分前の単勝の指数だけ": (["log_10"], None),
    "10分前の単勝 ＋ 板との差": (["log_10", "gap10"], "10分前の単勝の指数だけ"),
    "確定の単勝 ＋ 点数": (["log_final", "s1"], "確定の単勝の指数だけ"),
    "確定の単勝 ＋ 点数 ＋ 板との差": (["log_final", "s1", "gap10"], "確定の単勝 ＋ 点数"),
    "今の予想 ＋ 点数": (["log_model", "s1"], None),
    "今の予想 ＋ 点数 ＋ 板との差": (["log_model", "s1", "gap10"], "今の予想 ＋ 点数"),
}
MAIN = "確定の単勝 ＋ 板との差"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = gap_horses()
    chosen, weights = forward_forms(horses)
    text = ["# H55 買う時刻の券種どうしの食い違い（10分前の3連単の板と単勝）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"板のあるレース: {horses['race_id'].nunique():,}（{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}）。", "", *result_lines(horses, chosen, weights)]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H55-買う時刻の券種どうしの食い違い.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def result_lines(horses: pd.DataFrame, chosen: dict[str, np.ndarray], weights: dict[str, list[np.ndarray]]) -> list[str]:
    """当てたレースの表。重みを決めるレースが足りず、当てたレースが1つも無ければ、データ不足と書くだけにする。"""
    tested = np.isfinite(chosen[MAIN])
    if not tested.any():
        return [f"**データ不足。** 重みを決めるのに {_MIN_TRAIN_RACES} レース要るが、区切りの日より前にそれだけの板が無く、当てられるレースが 0。", ""]
    part, chosen = horses[tested].reset_index(drop=True), {name: values[tested] for name, values in chosen.items()}
    return [f"当てたレース: {part['race_id'].nunique():,}（{part['date'].min():%Y-%m-%d}〜{part['date'].max():%Y-%m-%d}）。", "",
            "## 勝ち馬の対数の確率（比べる相手の形との差。レースごと）", "", pd.DataFrame(gain_rows(part, chosen)).to_markdown(index=False), "",
            "## 決めた重み（期間ごと。先頭は出発点の指数）", "", pd.DataFrame({name: [str(np.round(value, 3).tolist()) for value in values] for name, values in weights.items()}).T.to_markdown(), "",
            "## いちばん確率の高い馬（◎ に当たる）の的中率と単勝の回収率（確定の払戻）", "", pd.DataFrame(top_rows(part, chosen)).to_markdown(index=False), "",
            f"## 10分前の単勝オッズで期待値 {_VALUE_LINE} 以上と見た馬の単勝（確定の払戻）", "", pd.DataFrame(value_rows(part, chosen)).to_markdown(index=False), "",
            "## 板との差と、ほかの量の相関（当てたレースの馬）", "", pd.DataFrame([relations(part)]).to_markdown(index=False), ""]


def gap_horses() -> pd.DataFrame:
    """10分前の3連単の板が全部の馬にあるレースの馬の表。列: race_id・date・no・won・win10・win_final・model と、材料（log_final・log_10・log_model・s1・gap10）。"""
    folder = REPORTS / "発走前のオッズで学び直す"
    decision = DecisionLoader(RelearnedModelHorses(folder / "印の成績の予測", LATE, HORSES, folder), LATE, CACHE).load()
    horses = horse_rows(decision)
    horses["race_id"] = decision.combos.rids[horses["race"].to_numpy()].astype(str)
    horses["board1"] = board_first_share(decision)[horses["race"].to_numpy(), horses["no"].to_numpy()]
    horses = horses.merge(stage_scores()[["race_id", "no", "s1"]], on=["race_id", "no"], how="left")
    known = horses[["board1", "s1"]].notna().all(axis=1) & (horses["board1"] > 0)
    horses = horses[known.groupby(horses["race"]).transform("all")].sort_values(["date", "race_id", "no"], kind="stable").reset_index(drop=True)
    horses["model"] = horses["model_win"] / horses.groupby("race_id", sort=False)["model_win"].transform("sum")
    return horses.assign(log_final=np.log(horses["q_final"]), log_10=np.log(horses["q10"]), log_model=np.log(horses["model"]), gap10=np.log(horses["board1"] / horses["q10"]))


def board_first_share(decision: DecisionSet) -> np.ndarray:
    """（レースの数, 19）の表: 10分前の3連単の板が言う1着の確率（馬番ごと。板の無いレースは NaN・板に1着の組が無い馬は 0）。"""
    combos = decision.combos
    inverse = np.where(np.isfinite(decision.board10) & (decision.board10 > 0), 1.0 / np.where(decision.board10 > 0, decision.board10, 1.0), 0.0)
    first = np.zeros((combos.race_count, _MAX_NO + 1))
    np.add.at(first, (combos.race_of_row(), combos.h[:, 0].astype(np.int64)), inverse)
    total = first.sum(axis=1, keepdims=True)
    return np.where(total > 0, first / np.where(total > 0, total, 1.0), np.nan)


def forward_forms(horses: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """形の名前 → 前の期間の重みで当てた確率（当てていない行は NaN）と、形の名前 → 期間ごとの重み。"""
    race, date, won = horses["race_id"].to_numpy(), horses["date"].to_numpy(), horses["won"].to_numpy()
    chosen, fitted = {}, {}
    for name, (columns, _) in FORMS.items():
        features = horses[columns].to_numpy(dtype=np.float64)
        probability, weights = np.full(len(horses), np.nan), []
        for first, last in zip(TEST_STARTS[:-1], TEST_STARTS[1:]):
            train, test = np.flatnonzero(date < np.datetime64(first)), np.flatnonzero((date >= np.datetime64(first)) & (date < np.datetime64(last)))
            if len(np.unique(race[train])) < _MIN_TRAIN_RACES or len(test) == 0:
                continue
            weights.append(ConditionalLogit().fit(features[train], won[train], race_starts(race[train]), np.eye(len(columns))[0]))
            probability[test] = ConditionalLogit.probability(features[test], weights[-1], race_starts(race[test]))
        chosen[name], fitted[name] = probability, weights
    return chosen, fitted


def gain_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    won = part["won"].to_numpy()
    days, market = part["date"].to_numpy()[won], np.log(part["q_final"].to_numpy()[won])
    rows = []
    for name, (_, against) in FORMS.items():
        own = np.log(chosen[name][won])
        row = {"形": name, "比べる相手": against or "", "レース": int(won.sum()), "確定の単勝の市場との差": round(float(np.mean(own - market)), 5)}
        if against is not None:
            gap = day_mean_interval(own - np.log(chosen[against][won]), days)
            row.update({"相手との差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
        rows.append(row)
    return rows


def top_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for name, probability in {**chosen, "（参考）確定の1番人気": part["q_final"].to_numpy()}.items():
        top = part.loc[pd.Series(probability).groupby(part["race_id"].to_numpy(), sort=False).idxmax().to_numpy()]
        back = day_ratio_interval(np.where(top["won"], top["win_final"], 0.0), np.ones(len(top)), top["date"].to_numpy())
        rows.append({"形": name, "レース": len(top), "的中率": round(float(top["won"].mean()), 4), "単勝の回収率": round(back["比"], 3), "90%の幅（下）": round(back["90%の幅（下）"], 3), "90%の幅（上）": round(back["90%の幅（上）"], 3)})
    return rows


def value_rows(part: pd.DataFrame, chosen: dict[str, np.ndarray]) -> list[dict[str, object]]:
    rows = []
    for name in ("10分前の単勝 ＋ 板との差", "今の予想 ＋ 点数", "今の予想 ＋ 点数 ＋ 板との差"):
        picked = part[chosen[name] * part["win10"].to_numpy() >= _VALUE_LINE]
        back = day_ratio_interval(np.where(picked["won"], picked["win_final"], 0.0), np.ones(len(picked)), picked["date"].to_numpy())
        rows.append({"形": name, "頭": len(picked), "的中": int(picked["won"].sum()), "回収率": round(back["比"], 3), "90%の幅（下）": round(back["90%の幅（下）"], 3), "90%の幅（上）": round(back["90%の幅（上）"], 3),
                     "確定 ÷ 10分前 のオッズの平均": round(float((picked["win_final"] / picked["win10"]).mean()), 3) if len(picked) else np.nan})
    return rows


def relations(part: pd.DataFrame) -> dict[str, object]:
    """板との差と、点数・10分前から確定への動き・予想と市場の比の相関。"""
    move = np.log(part["q_final"] / part["q10"])
    ratio = np.log(part["model"] / part["q10"])
    return {"馬": len(part), "点数 s1": round(float(np.corrcoef(part["gap10"], part["s1"])[0, 1]), 3), "10分前 → 確定の動き": round(float(np.corrcoef(part["gap10"], move)[0, 1]), 3),
            "予想 ÷ 10分前の市場": round(float(np.corrcoef(part["gap10"], ratio)[0, 1]), 3), "板との差の標準偏差": round(float(part["gap10"].std()), 3)}


if __name__ == "__main__":
    main()
