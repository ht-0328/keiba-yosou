"""入口 H63: 別のレースを除外された馬（競走馬除外情報）が、確定の単勝の市場の見立てとずれるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h63_exclusions.py

- 材料は2つだけ（``exclusion_materials.py``）: 前走から今回までに除外された回数と、今回の前 7日以内に除外された印。
- 確率 ∝ 確定の単勝の市場^w × exp(b · 材料)。重みは前の年までで決める。今の点数 s1 の上に足した形も並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H63-除外された馬.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.common_table import refresh_market  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.exclusion_materials import COLUMNS, SINCE_LAST, THIS_WEEK, exclusion_materials  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.h24_stacked_common import MULTIPLIERS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import stage_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import period_names  # noqa: E402

#: 形の名前 → 材料（先頭に確定の単勝の市場の対数が付く）と、差を見る相手。
FORMS = {"市場の指数だけ": ([], None), "＋ 除外の2つ": (COLUMNS, "市場の指数だけ"), "点数 s1": (["s1"], "市場の指数だけ"), "点数 s1 ＋ 除外の2つ": (["s1", *COLUMNS], "点数 s1")}
TEST_YEARS = tuple(range(2022, 2027))
_PERIODS = ("確かめる", "探す")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    horses = excluded_horses()
    log_market = np.log(horses["q_final"].to_numpy())
    made = {name: forward_fit(np.column_stack([log_market, *[horses[column].to_numpy() for column in columns]]), horses["won"].to_numpy(), horses["race_id"].to_numpy(),
                              horses["date"].dt.year.to_numpy(), TEST_YEARS) for name, (columns, _) in FORMS.items()}
    text = ["# H63 別のレースを除外された馬", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"馬: {len(horses):,}（{horses['race_id'].nunique():,}レース・{horses['date'].min():%Y-%m-%d}〜{horses['date'].max():%Y-%m-%d}。探す期間の当てた年は 2022〜2024年）。", "",
            "## 勝ち馬の対数の確率の差（相手の形との差。1行目の確かめる期間が、主な指標）", "", pd.DataFrame(gain_rows(horses, made)).to_markdown(index=False), "",
            "## 年ごとに決めた重み（市場の指数・前走からの回数・同じ週）", "", pd.DataFrame({year: [round(float(value), 3) for value in weights] for year, weights in made["＋ 除外の2つ"].weights.items()}).T.to_markdown(), "",
            "## 除外された馬と、されていない馬", "", pd.DataFrame(group_rows(horses)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H63-除外された馬.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def excluded_horses() -> pd.DataFrame:
    """馬の表（勝ち負け・確定の単勝の市場・払戻・点数 s1・除外の材料）。点数のあるレースだけ。レース・馬番の順。"""
    base = refresh_market(pd.read_parquet(CACHE / MULTIPLIERS, columns=["race_id", "date", "no"]))
    frame = base.merge(stage_scores()[["race_id", "no", "s1"]], on=["race_id", "no"], how="left")
    frame = complete_races(frame, ["q_final", "s1"])
    made = exclusion_materials(frame)
    frame = frame.assign(**{name: made[name].to_numpy() for name in COLUMNS}, period=period_names(frame["date"]))
    return frame


def gain_rows(horses: pd.DataFrame, made: dict) -> list[dict[str, object]]:
    won, period = horses["won"].to_numpy(dtype=bool), horses["period"].to_numpy()
    rows = []
    for span in _PERIODS:
        for name, (_, against) in FORMS.items():
            if against is None:
                continue
            kept = won & (period == span) & np.isfinite(made[name].probability)
            gap = np.log(made[name].probability[kept]) - np.log(made[against].probability[kept])
            row = day_mean_interval(gap, horses["date"].to_numpy()[kept])
            rows.append({"期間": span, "形": name, "相手": against, "レース": row["レース"], "差": round(row["平均"], 6), "90%の幅（下）": round(row["90%の幅（下）"], 6),
                         "90%の幅（上）": round(row["90%の幅（上）"], 6), "片側のp": round(row["片側のp"], 5)})
    return rows


def group_rows(horses: pd.DataFrame) -> list[dict[str, object]]:
    """除外の有無ごとの、頭数の割合・実際の勝ち ÷ 市場の見込み・単勝の回収率。"""
    since, week = horses[SINCE_LAST].to_numpy(), horses[THIS_WEEK].to_numpy()
    groups = {"除外なし": since == 0, "前走から1回": since == 1, "前走から2回以上": since >= 2, "同じ週に除外": week == 1}
    rows = []
    for span in _PERIODS:
        inside = (horses["period"] == span).to_numpy()
        for name, chosen in groups.items():
            part = horses[inside & chosen]
            days = part["date"].to_numpy()
            ratio = day_ratio_interval(part["won"].to_numpy(dtype=float), part["q_final"].to_numpy(), days)
            paid = day_ratio_interval(np.where(part["won"], part["final_odds"], 0.0), np.ones(len(part)), days)
            rows.append({"期間": span, "馬": name, "割合": f"{len(part) / inside.sum():.1%}", "勝ち ÷ 市場の見込み": f"{ratio['比']:.3f}（{ratio['90%の幅（下）']:.3f}〜{ratio['90%の幅（上）']:.3f}）",
                         "単勝の回収率": f"{paid['比']:.1%}（{paid['90%の幅（下）']:.1%}〜{paid['90%の幅（上）']:.1%}）"})
    return rows


if __name__ == "__main__":
    main()
