"""本命の作り（final_fit.py）で、材料の組を1つずつ外す・枠連を足す、の効きを見る。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k11_ablation.py"

出力は data/scores-本命-K<K>.parquet（全部の材料）・data/scores-本命+枠連…、kochi/11-材料の効き.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import final_fit  # noqa: E402
import k05_linear as linear  # noqa: E402
import linear_model  # noqa: E402
import market  # noqa: E402
import pandas as pd  # noqa: E402
import stage_model  # noqa: E402

GROUPS = linear_model.USED


PARTS = ("作る（買う時刻のオッズ）", "作る（確定オッズ・参考）", "選ぶ")
HEAD = ["予想", *[f"{part} {name}" for part in PARTS for name in ("1着", "2着", "3着", "合計÷誤差")]]


def compared(rows: pd.DataFrame, scores: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    """市場の補正だけとの差（期間とオッズの出どころごと。1着・2着・3着の段と、合計 ÷ 標準誤差）。"""
    names = ["ll1", "ll2", "ll3"]
    mine, plain = stage_model.log_likelihood(rows, scores).set_index("race_id"), base.set_index("race_id")
    gap, live = mine[names] - plain[names], rows.drop_duplicates("race_id").set_index("race_id")["source"].reindex(mine.index) == market.LIVE
    make, cells = here.is_make(mine["race_date"]), []
    for mask in (make & live, make & ~live, here.is_choose(mine["race_date"])):
        total = gap[mask].sum(axis=1)
        cells += [*[f"{value:+.4f}" for value in gap[mask].mean()], f"{total.mean() / (total.std() / max(len(total), 1) ** 0.5):+.1f}（{len(total)}）"]
    return cells


def main() -> None:
    common.lower_priority()
    minutes = tuple(int(value) for value in sys.argv[1:]) or (14, 12)
    data = final_fit.Data(minutes)
    main_k, table = minutes[0], []
    rows = data.applied[main_k]
    plain = final_fit.market_only(data, main_k)
    base = stage_model.log_likelihood(rows, plain)
    plain.to_parquet(here.DATA / f"scores-市場の補正-K{main_k}.parquet", index=False)
    variants = [("本命（11組の材料）", GROUPS, False), ("本命＋枠連", GROUPS, True), ("「相手」の組も足す", [*GROUPS, "相手"], False)] + [(f"{group}を外す", [name for name in GROUPS if name != group], False) for group in GROUPS]
    for title, groups, bracket in variants:
        found, models = final_fit.walk(data, linear_model.columns(groups), bracket)
        table.append([title, *compared(rows, found[main_k], base)])
        print(" | ".join(table[-1]), flush=True)
        if title.startswith("本命"):
            for k in minutes:
                found[k].to_parquet(here.DATA / f"scores-本命{'枠連' if bracket else ''}-K{k}.parquet", index=False)
            for model in models[main_k, "2026-01-01"]:
                linear.show(model)
    text = [f"# 材料の効き（本命の作り。発走 {main_k} 分前。市場の補正だけとの対数尤度の差）", "", "比べる相手は、市場の確率の効き方だけをファイナルで学んだもの（final_fit.market_only）。", "", "「外す」の行の数字が「本命」より小さいほど、その組が効いている。", "", common.table(HEAD, table), ""]
    (here.OUT / "11-材料の効き.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
