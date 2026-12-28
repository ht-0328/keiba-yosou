"""実際の発走前のオッズ（記録の 0B30）を見積もりの材料に足すと、確定オッズにどれだけ近づくか。c19 がためた分を使う。

    uv run python "research/地方の4対象の予想/analysis/pools/c21_live_in_estimate.py"

- 材料は log(見積もり。馬連も使うもの) と log(実際の発走前のオッズ)。log(確定オッズ) に当てる重みを、前半の日のレースだけで決め（確定の票の割合で重みを付けた最小二乗）、後半の日のレースで数える。
- 前半か後半のレースが FEWEST より少ない対象と券種は出さない。
- 数えているのは答え合わせだけで、買い方の成績ではない。
出力: 実際のオッズを足した見積もり.md・.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import common  # noqa: E402
from c19_live_vs_estimate import STORE, spread, with_answers  # noqa: E402
from pool_final import FinalOdds  # noqa: E402
from pool_layout import SOLD  # noqa: E402
from pool_shelf import RecordShelf  # noqa: E402

NAME, FEWEST = "実際のオッズを足した見積もり", 40
#: 材料の組 → 使う列。
FORMS = {"見積もりだけ": ["hat_q"], "実際だけ": ["live"], "両方": ["hat_q", "live"]}


def halves(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """日で前半と後半に分ける（同じ日のレースは、同じ側に入る）。"""
    days = sorted(set(table["date"]))
    early = table["date"].isin(days[:len(days) // 2])
    return table[early], table[~early]


def columns(table: pd.DataFrame, names: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(table)), *(np.log(table[name].to_numpy(dtype=float)) for name in names)])


def learn(table: pd.DataFrame, names: list[str]) -> np.ndarray:
    """定数と、材料ごとの重み。売れている組ほど大事なので、確定の票の割合で重みを付ける。"""
    root = np.sqrt(1.0 / table["final"].to_numpy(dtype=float))
    return np.linalg.lstsq(columns(table, names) * root[:, None], np.log(table["final"].to_numpy(dtype=float)) * root, rcond=None)[0]


def rows_of(table: pd.DataFrame) -> list[dict]:
    """1つの対象・券種・買う時刻の、材料ごとの当たり具合。"""
    early, late = halves(table)
    if min(early["race_id"].nunique(), late["race_id"].nunique()) < FEWEST:
        return []
    out, answer, weight = [], np.log(late["final"]), 1.0 / late["final"]
    for form, names in FORMS.items():
        beta = learn(early, names)
        gap = answer - columns(late, names) @ beta
        used = dict(zip(names, beta[1:]))
        out.append({"材料": form, "決めたレース": early["race_id"].nunique(), "数えたレース": late["race_id"].nunique(), **spread(gap), "票の重みのずれ": np.exp(np.average(gap.abs(), weights=weight)),
                    "見積もりの重み": used.get("hat_q", np.nan), "実際の重み": used.get("live", np.nan)})
    return out


def main() -> None:
    common.lower_priority()
    whole = pd.concat([pd.read_parquet(path) for path in sorted(STORE.glob("*.parquet"))], ignore_index=True)
    table = with_answers(whole, FinalOdds(RecordShelf()))
    table = table[(table["state"] == SOLD) & table["final"].notna() & table["hat_q"].notna()]
    keys = ["minutes", "target", "ticket"]
    out = pd.DataFrame([dict(zip(keys, name)) | row for name, part in table.groupby(keys, sort=False) for row in rows_of(part)])
    out.to_csv(pool_paths.REPORT / f"{NAME}.csv", index=False, encoding="utf-8-sig")
    text = f"# 実際の発走前のオッズを、見積もりの材料に足す\n\n{table['date'].min()}〜{table['date'].max()}。前半の日で重みを決めて、後半の日で数えた。買い方の成績ではなく、オッズの見積もりの答え合わせ。\n\n{out.to_markdown(index=False, floatfmt='.3f')}\n"
    (pool_paths.REPORT / f"{NAME}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
