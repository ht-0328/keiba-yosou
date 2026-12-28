"""ほかの券種の票を足した予想で単勝1点を買うと、確定オッズを知っていた場合にどこまで届くか（上限。実際には買えない）。

    uv run python "research/地方の予想の作り直し/analysis/a50_pool_ceiling.py"

- 予想: a36 の「確定の単勝＋材料を全部」（種5つの平均）に、a43 の券種から読む確率を足す。重みは作る期間で決め、選ぶ期間にそのまま当てる。
- 買い方: 勝つ確率 5% 以上で、期待値（確率 × 確定の単勝オッズ）がいちばん高い馬を1点。線は作る期間で購入率 10・20・30% になる値。
- 発走前に見えるのは、馬連・枠連・複勝の途中のオッズまで。だからここの数字は「これ以上は望めない」という目安にだけ使う。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/50-券種の情報を足した上限（確定オッズ）.md。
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
import common  # noqa: E402
import frame  # noqa: E402

SETS = {"足さない": (), "＋複勝・枠連": ("複勝", "枠連"), "＋馬連": ("馬連",), "＋複勝・枠連・馬連": ("複勝", "枠連", "馬連"), "＋馬単・3連単": ("馬単", "3連単"), "＋7つ全部": tuple(final_pools.NAMES)}


def load() -> pd.DataFrame:
    table = final_pools.runners().merge(pd.read_parquet(common.DATA / "final-strength.parquet"), on=["race_id", "horse_no"], how="inner")
    raw = pd.concat([pd.read_parquet(common.DATA / f"teacher-variants-{year}.parquet") for year in (2024, 2025, 2026)], ignore_index=True)
    names = [f"s{seed}" for seed in variants.SEEDS]
    raw["shift"] = raw[names].mean(axis=1)
    table = table.merge(raw[["race_id", "horse_no", "shift"]], on=["race_id", "horse_no"], how="left").sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    table["p0"] = a21_softmax.group_softmax((np.log(table["m"]) + table["shift"].fillna(0.0)).to_numpy(float), a21_softmax.race_starts(table["race_id"]))
    return table


def stats(part: pd.DataFrame, line: float) -> list[str]:
    pool = part[part["p"] >= transfer_plans.P_MIN]
    best = pool.loc[pool.groupby("race_id")["ev"].idxmax()]
    best = best[best["ev"] >= line]
    paid = best["win_payout"].fillna(0).to_numpy(float) / 100.0
    return [common.pct(len(best) / part["race_id"].nunique()), common.pct((paid > 0).mean()), common.pct(paid.mean()), common.pct((paid.sum() - np.sort(paid)[-5:].sum()) / len(paid))]


def main() -> None:
    common.lower_priority()
    table = load()
    parts = {period: table[frame.period_mask(table["race_date"], period)].reset_index(drop=True) for period in ("作る", "選ぶ")}
    starts = {period: a21_softmax.race_starts(part["race_id"]) for period, part in parts.items()}
    rows = []
    for title, names in SETS.items():
        weights = final_pools.fit(final_pools.design(parts["作る"], names, "p0"), parts["作る"]["won"].to_numpy(float), starts["作る"])
        for period, part in parts.items():
            part["p"] = a21_softmax.group_softmax(final_pools.design(part, names, "p0") @ weights, starts[period])
            part["ev"] = part["p"] * part["win_odds"]
        best = parts["作る"][parts["作る"]["p"] >= transfer_plans.P_MIN].groupby("race_id")["ev"].max()
        for rate in transfer_plans.RATES:
            line = float(best.nlargest(int(round(parts["作る"]["race_id"].nunique() * rate))).min())
            rows.append([title, f"{rate:.0%}", f"{line:.2f}", *[cell for part in parts.values() for cell in stats(part, line)]])
    head = ["足す券種", "購入率の線", "期待値の線", *[f"{period}の{what}" for period in parts for what in ("購入率", "的中率", "回収率", "上位5件を除く")]]
    out = ["# 券種の情報を足した上限（確定オッズ・単勝1点）", "", "**確定オッズを予想にも期待値にも使っているので、実際に買える成績ではない。** 最後の評価の期間は含めていない。", "", common.table(head, rows), ""]
    (common.REPORTS / "50-券種の情報を足した上限（確定オッズ）.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
