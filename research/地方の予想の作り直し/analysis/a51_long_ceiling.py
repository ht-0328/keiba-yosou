"""馬連の票を足す効きを、2022 年からの長い期間で見る（確定オッズ・単勝1点の上限。実際には買えない）。

    uv run python "research/地方の予想の作り直し/analysis/a51_long_ceiling.py"

- a50 は期間が短く、回収率のぶれ（95% で ±15% ほど）が効きより大きい。ここでは 2022〜2026-03 の全レースで見る。
- 予想は a36（その年より前だけで学んだもの）。馬連を足す重みは、当てる年を除いた年で決める。期待値の線は、当てる年を除いた年で購入率 10・20・30% になる値。
- 「期待値の平均」と「回収率」を並べて、予想の期待値がどれだけ高めに出ているか（選んだ馬ほど外れやすい分）も見る。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/51-馬連を足した上限（2022年から・確定オッズ）.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a21_softmax  # noqa: E402
import a34_transfer_plans as transfer_plans  # noqa: E402
import a36_teacher_variants as variants  # noqa: E402
import a43_final_pools as final_pools  # noqa: E402
import a48_quinella_transfer as quinella  # noqa: E402
import common  # noqa: E402

YEARS = (2022, 2023, 2024, 2025, 2026)
SETS = {"足さない": [], "＋馬連": ["gap"]}


def load() -> pd.DataFrame:
    table = pd.read_parquet(common.FEATURES, columns=["race_id", "horse_no", "race_date", "year", "ran", "finish", "win_odds", "win_payout"], filters=[("year", ">=", YEARS[0])])
    table = table[table["ran"] & (table["win_odds"] > 0) & (table["race_date"] < common.TEST_FROM)].copy()
    table["won"] = (table["finish"] == 1).astype(int)
    table = table[table.groupby("race_id")["won"].transform("sum") == 1].copy()
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in YEARS], ignore_index=True)
    raw["shift"] = raw[[f"s{seed}" for seed in variants.SEEDS]].mean(axis=1)
    table = table.merge(raw[["race_id", "horse_no", "shift"]], on=["race_id", "horse_no"], how="inner").merge(pd.read_parquet(quinella.STRENGTH), on=["race_id", "horse_no"], how="left")
    table = table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    inverse = 1.0 / table["win_odds"]
    table["m"] = inverse / inverse.groupby(table["race_id"]).transform("sum")
    table["gap"], table["base"] = quinella.gap(table["q_quinella"], table["m"]), np.log(table["m"]) + table["shift"]
    return table


def picks(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """年ごとに、ほかの年で決めた重みで確率を作り、レースごとに期待値がいちばん高い馬を選ぶ（loglik は勝ち馬の対数確率の表に付ける）。"""
    parts = []
    for year in YEARS:
        other, here = table[table["year"] != year], table[table["year"] == year].copy()
        weights = final_pools.fit(other[["base", *names]].to_numpy(float), other["won"].to_numpy(float), a21_softmax.race_starts(other["race_id"]))
        here["p"] = a21_softmax.group_softmax(here[["base", *names]].to_numpy(float) @ weights, a21_softmax.race_starts(here["race_id"]))
        here["loglik"] = np.log(here["p"].clip(lower=1e-9)).where(here["won"] == 1).groupby(here["race_id"]).transform("max")
        parts.append(here)
    done = pd.concat(parts, ignore_index=True)
    done["ev"] = done["p"] * done["win_odds"]
    done["best"] = done["ev"].where(done["p"] >= transfer_plans.P_MIN, -1.0)
    return done.loc[done.groupby("race_id")["best"].idxmax()].sort_values("race_id").reset_index(drop=True)


def main() -> None:
    common.lower_priority()
    table = load()
    chosen = {title: picks(table, names) for title, names in SETS.items()}
    gap = chosen["＋馬連"]["loglik"] - chosen["足さない"]["loglik"]
    rows = []
    for title, best in chosen.items():
        for rate in transfer_plans.RATES:
            parts = []
            for year in YEARS:
                other = best[best["year"] != year]
                line = other["best"].nlargest(int(round(len(other) * rate))).min()
                parts.append(best[(best["year"] == year) & (best["best"] >= line)])
            done = pd.concat(parts)
            paid = done["win_payout"].fillna(0).to_numpy(float) / 100.0
            rows.append([title, f"{rate:.0%}", f"{len(done):,}", common.pct((paid > 0).mean()), f"{done['ev'].mean():.2f}", common.pct(paid.mean()), f"±{1.96 * paid.std(ddof=1) / len(paid) ** 0.5:.1%}",
                         *[common.pct(part["win_payout"].fillna(0).mean() / 100.0) for part in parts]])
    out = ["# 馬連を足した上限（2022 年〜2026 年 3 月・確定オッズ・単勝1点）", "", "**確定オッズを予想にも期待値にも使っているので、実際に買える成績ではない。** 最後の評価の期間は含めていない。", "",
           f"勝ち馬の対数尤度の差（＋馬連 − 足さない）: {gap.mean():+.4f}（差 ÷ 標準誤差 {gap.mean() / gap.std(ddof=1) * len(gap) ** 0.5:+.1f}・{len(gap):,} レース）", "",
           common.table(["予想", "購入率の線", "点数", "的中率", "期待値の平均", "回収率", "95% の幅", *[f"{year} 年" for year in YEARS]], rows), ""]
    (common.REPORTS / "51-馬連を足した上限（2022年から・確定オッズ）.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
