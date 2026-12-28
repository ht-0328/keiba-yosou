"""市場と専用の予想を混ぜると、勝ち馬の当たり具合がどれだけ良くなるか（確定オッズ。オッズを差し替える前の、材料の値打ちの確かめ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_blend as b
import g_common as g
import g_models as m
from g_common import common

SETS = {"市場だけ（引き戻しなしの1つ）": ["log_m"], "市場＋専用": ["log_m", "log_own"], "市場＋専用＋地方馬": ["log_m", "log_own", "local"], "全部": b.NAMES}


def difference(table: pd.DataFrame, left: str, right: str) -> tuple[float, float, float]:
    """勝ち馬の対数尤度の差（left − right）の平均と、レース単位の再抽出の幅。"""
    win = table[(table["won"] == 1) & table["ran"]].drop_duplicates("race_id")
    gap = (np.log(win[left]) - np.log(win[right])).to_numpy()
    rng = np.random.default_rng(g.SEED)
    means = gap[rng.integers(0, len(gap), (4000, len(gap)))].mean(axis=1)
    return gap.mean(), *np.quantile(means, [0.025, 0.975])


def main() -> None:
    common.lower_priority()
    table = pd.read_parquet(g.DATA / "ability.parquet")
    lines = ["# 専用の予想を市場に足した効き（確定オッズ。1レースあたりの対数尤度）", ""]
    rows = []
    for own in ("p_own", "p_tree", "p_logit"):
        part = b.prepare(table[table["ran"]], "final_win", own)
        for title, names in SETS.items():
            part[title], betas = b.walk(part, part, names)
            for period, first, end in (("作る", "2020-01-01", "2024-07-01"), ("選ぶ", "2024-07-01", g.RESEARCH_END)):
                some = part[part["race_date"].between(first, end, inclusive="left")]
                mean, low, high = difference(some, title, "m")
                rows.append([own, title, period, f"{m.score_line(some, 'm')[0]:.4f}", f"{m.score_line(some, title)[0]:.4f}", f"{mean:+.4f}", f"{low:+.4f}〜{high:+.4f}", np.round(betas[2025], 2).tolist()])
    lines.append(common.table(["専用の予想", "混ぜ方", "期間", "市場だけ", "混ぜたあと", "差", "幅", "2025年の係数"], rows))
    g.write(g.OUT / "05-市場に足した効き.md", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
