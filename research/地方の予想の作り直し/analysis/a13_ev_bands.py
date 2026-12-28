"""買い目の候補（a12 の出力）を、券種ごとに、期待値の帯・期待値の順位ごとに全部買ったときの成績。作る期間と選ぶ期間。

    uv run python "research/地方の予想の作り直し/analysis/a13_ev_bands.py" 12 full

予想に妙味があるなら、期待値の高い帯ほど回収率が高くなるはず。最後の評価の期間は読まない。
出力は reports/地方の予想の作り直し/06-期待値の帯ごとの成績.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

EDGES = [0, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 99]
HEAD = ["帯", "点数", "買ったレースの割合", "買い目の的中率", "回収率", "上位5件を除いた回収率", "払戻の見込みの中央", "的中の払戻の中央"]


def rows_by(done: pd.DataFrame, key: pd.Series, races: int) -> list[list[object]]:
    rows = []
    for name, part in done.groupby(key, observed=True, sort=True):
        part = part[part["stake"] > 0]
        if part.empty:
            continue
        stake, paid = part["stake"].sum(), part["paid"].sum()
        hits = part[part["paid"] > 0]
        rows.append([str(name), f"{len(part):,}", common.pct(part["race_id"].nunique() / races), common.pct(len(hits) / len(part)), common.pct(paid / stake),
                     common.pct(settle.without_top(part, 5)), f"{part['pay_hat'].median():,.0f}", f"{hits['payout'].median():,.0f}" if len(hits) else "－"])
    return rows


def main() -> None:
    common.lower_priority()
    offset, kind = int(sys.argv[1]), sys.argv[2]
    table = frame.deck(offset, "作る＋選ぶ")
    cands = pd.read_parquet(common.DATA / f"cands-K{offset}-{kind}-作る＋選ぶ.parquet").assign(stake=100)
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    done = settle.settle(cands, frame.payouts(), frame.refunds(table))
    done["race_date"] = done["race_id"].map(dates)
    out = [f"# 期待値の帯ごとの成績（発走 {offset} 分前・予想 {kind}）", "",
           "買い目の候補を、期待値（的中の確率 × 払戻の見込み）の帯ごとに 100 円ずつ全部買ったときの成績。払戻は確定の値。出走しなかった馬を含む買い目は返還として外す。",
           "3連単などは、レース×券種ごとに期待値の上位 20 組と確率の上位 20 組だけが候補。最後の評価の期間（2026-04〜）は含めていない。", ""]
    for period in ("作る", "選ぶ"):
        part = done[frame.period_mask(done["race_date"], period)]
        races = part["race_id"].nunique()
        out += [f"## {period}期間（{races:,} レース）", ""]
        for ticket in settle.TICKETS:
            one = part[part["ticket"] == ticket]
            if one.empty:
                continue
            band = pd.cut(one["ev"], EDGES, right=False)
            out += [f"### {ticket}: 期待値の帯ごと", "", common.table(HEAD, rows_by(one, band, races)), ""]
            top = one[one["rank_ev"] <= 10]
            group = pd.cut(top["rank_ev"], [0, 1, 3, 5, 10], labels=["1位", "2〜3位", "4〜5位", "6〜10位"])
            out += [f"### {ticket}: レースの中の期待値の順位ごと", "", common.table(HEAD, rows_by(top, group, races)), ""]
            likely = one[one["rank_p"] <= 10]
            group = pd.cut(likely["rank_p"], [0, 1, 3, 5, 10], labels=["1位", "2〜3位", "4〜5位", "6〜10位"])
            out += [f"### {ticket}: レースの中の確率の順位ごと", "", common.table(HEAD, rows_by(likely, group, races)), ""]
    (common.REPORTS / "06-期待値の帯ごとの成績.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
