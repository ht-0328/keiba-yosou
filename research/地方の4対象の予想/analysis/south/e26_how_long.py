"""並行記録で良し悪しが分かるまでに、どれだけかかるかの見積もり。

    python e26_how_long.py            # 出力は south/data/seen/how-long.csv

- もう見た3期間の開催日を、月数の分だけくじで選び直して（4,000 回）、案と今の形の回収率、同じ日どうしの差が、どれだけ揺れるかを出す。
- 「差の幅」は、案の回収率 − 今の形の回収率 の 95% の幅の半分。これより小さい差は、その月数の記録では見分けられない。
- 「今の形を上回る割合」は、案の本当の良さが、もう見た期間の差のとおり・半分・ゼロだったとき、その月数の記録で案の回収率が今の形より高く出る割合。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import candidates_live
import common
import e24_same_bets
import forms
import outcomes
import rates
import seen

MONTHS, ROUNDS = (3, 6, 12, 24), 4000


def by_day(rows: pd.DataFrame, days: list[str]) -> np.ndarray:
    """開催日ごとの（買った額, 払戻）。"""
    some = rows[rows["stake"] > 0]
    table = pd.DataFrame({"stake": some["stake"], "paid": some["back"] * some["stake"]}).groupby(some["date"]).sum()
    return table.reindex(days, fill_value=0.0).to_numpy(float)


def one(offset: int, name: str, days: list[str], per_month: float, dice: np.random.Generator) -> list[dict]:
    table = outcomes.table(offset)
    plan, now = by_day(forms.FORMS[e24_same_bets.FORM[name]](table), days), by_day(outcomes.picked(table), days)
    seen_gap, out = plan[:, 1].sum() / plan[:, 0].sum() - now[:, 1].sum() / now[:, 0].sum(), []
    for months in MONTHS:
        picks = dice.integers(0, len(days), (ROUNDS, round(per_month * months)))
        left, right = plan[picks].sum(axis=1), now[picks].sum(axis=1)
        back, gap = left[:, 1] / left[:, 0], left[:, 1] / left[:, 0] - right[:, 1] / right[:, 0]
        half = [float(np.quantile(value, 0.975) - np.quantile(value, 0.025)) / 2 for value in (back, gap)]
        level = {share: float((gap - (1 - share) * seen_gap > 0).mean()) for share in (1.0, 0.5, 0.0)}
        out.append({"分前": offset, "案": name, "月数": months, "もう見た期間の差": seen_gap, "回収率の幅（半分）": half[0], "差の幅（半分）": half[1], "上回る割合・差が見たとおり": level[1.0], "上回る割合・差が半分": level[0.5], "上回る割合・差がゼロ": level[0.0]})
    return out


def main() -> None:
    common.lower_priority()
    races, dice = rates.held(), np.random.default_rng(20261228)
    days = sorted(races["date"].unique())
    per_month = len(days) / races["date"].str[:7].nunique()
    rows = [row for offset in (14, 12) for name in candidates_live.CANDIDATES for row in one(offset, name, days, per_month, dice)]
    out = pd.DataFrame(rows)
    out.to_csv(seen.FOLDER / "how-long.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
