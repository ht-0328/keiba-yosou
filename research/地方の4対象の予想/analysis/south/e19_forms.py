"""買い方の形の比べ: forms.py の形を、3期間 × 2つの時刻 × 3つの予想（決めた方式の予想と、その半分ずつ）で数える。

    python e19_forms.py            # 出力は south/data/seen/forms.csv・forms-slices.csv

- 形はどれも決めた方式の線（枠連 1.20・単勝 1.10）を動かさない。動かすのは「どのレース・どの組を残すか」だけ。
- 予想を替えても同じ向きに出るかを見る。1つの予想での良し悪しは、少しの違いで大きく動くため（同じレースなので、独立した確かめではない）。
"""

from __future__ import annotations

import sys

import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import common
import forms
import outcomes
import rates
import seen

CUTS = {"四半期": lambda rows: rows["date"].str[:4] + "年" + ((rows["date"].str[5:7].astype(int) + 2) // 3).astype(str) + "期", "月": lambda rows: rows["date"].str[:7],
        "競馬場": lambda rows: rows["venue"].map(rates.VENUES), "券種": lambda rows: rows["ticket"]}


def sliced(rows: pd.DataFrame, head: dict) -> list[dict]:
    """切り口ごとの点数・的中・回収率（返還は除く）。"""
    some, out = rows[rows["stake"] > 0], []
    for cut, key in CUTS.items():
        for name, part in some.groupby(key(some)):
            for period in ("計", *seen.NAMES) if cut in ("競馬場", "券種") else ("計",):
                each = part if period == "計" else part[part["period"] == period]
                if len(each):
                    out.append({**head, "切り口": cut, "値": name, "期間": period, "点数": len(each), "レース": each["race_id"].nunique(), "的中": int(each["won"].sum()), "回収率": each["back"].mean(),
                                "運を除く": (each["mix"] * each["final"]).mean(), "損益": 100 * (each["back"] - 1).sum()})
    return out


def main() -> None:
    common.lower_priority()
    cells, slices = [], []
    for offset in (14, 12):
        for model in seen.FORMS:
            table = outcomes.table(offset, model)
            for name, form in forms.FORMS.items():
                rows, head = form(table), {"分前": offset, "予想": model, "形": name}
                cells += [{**head, "期間": period, **rates.stats(rows, period)} for period in seen.NAMES]
                slices += sliced(rows, head) if model == seen.FORMS[0] else []
            print(f"K{offset} {model}", flush=True)
    pd.DataFrame(cells).to_csv(seen.FOLDER / "forms.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(slices).to_csv(seen.FOLDER / "forms-slices.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    sys.exit(main())
