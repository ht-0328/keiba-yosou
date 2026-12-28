"""今の方式の、実際に出した通知の成績を4対象ごとに数える（利用者に現状を説明するための数。新しい方式の調整には使わない）。

    uv run python "research/地方の4対象の予想/analysis/audit/a07_current_method.py"

- もとは通知の記録の JSON（地方の 直前.json・高知ファイナル.json・ばんえいの .json）。当時の買い目を変えずに、写しにある払戻で精算する。
- 母数は、対象ごとに記録が残り始めた日から写しの最後の日までの、行われた全レース。パソコンが止まっていて通知の無い日のレースも母数に入れる。
出力は reports/地方の4対象の予想/audit/今の方式の通知の成績.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import settle as old  # noqa: E402

NOTIFY = base.PROJECT / "reports" / "発走前の通知"
OUT = base.REPORTS / "audit" / "今の方式の通知の成績.md"
LAST = "2026-12-27"


def local_bets(race_id: str, body: dict) -> list[tuple]:
    """地方の「買う馬」から、書いてある組だけを買い目にする（昔の形は、馬単などの欄が無いので単勝だけになる）。"""
    rows = []
    for buy in body.get("買う馬") or []:
        axis, others = buy["馬番"], list(buy.get("相手") or [])
        rows.append((race_id, "単勝", axis, 0, 0))
        rows += [(race_id, "馬単", axis, second, 0) for second in buy.get("馬単の相手") or []]
        rows += [(race_id, "3連単", axis, second, third) for second in buy.get("3連単の2着") or [] for third in others if third != second]
        for partner in buy.get("ワイドと馬連の相手") or []:
            rows += [(race_id, ticket, axis, partner, 0) for ticket in ("ワイド", "馬連")]
            rows += [(race_id, "3連複", axis, partner, third) for third in others if third != partner]
    return rows


def kochi_bets(race_id: str, body: dict) -> list[tuple]:
    return [(race_id, ticket, *(list(pick) + [0, 0])[:3]) for ticket, picks in (body.get("買い目") or {}).items() for pick in picks]


def banei_bets(race_id: str, body: dict) -> list[tuple]:
    return [(race_id, "3連単", *pick["order"]) for pick in body.get("picks") or []]


def collect() -> tuple[pd.DataFrame, pd.DataFrame]:
    """（記録のあったレース: race_id・kind、買い目の表）。"""
    seen, bets = [], []
    for pattern, kind, build in (("地方/2026-*/*.直前.json", "地方", local_bets), ("地方/2026-*/*.高知ファイナル.json", "高知ファイナル", kochi_bets), ("ばんえい/2026-*/*.json", "ばんえい", banei_bets)):
        for path in sorted(NOTIFY.glob(pattern)):
            race_id = path.name.split(".")[0]
            seen.append((race_id, kind))
            bets += [(kind, *row) for row in build(race_id, json.loads(path.read_text(encoding="utf-8")))]
    return pd.DataFrame(seen, columns=["race_id", "kind"]), pd.DataFrame(bets, columns=["kind", "race_id", "ticket", "a", "b", "c"]).assign(stake=100)


def ticket_rows(done: pd.DataFrame) -> list[list[object]]:
    return [[name, int(row["点数"]), int(row["的中"]), f"{row['購入額']:,.0f}", f"{row['払戻額']:,.0f}", common.pct(row["回収率"])] for name, row in old.by(done, "ticket").iterrows()]


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    races = pd.read_parquet(base.DATA / "races.parquet")
    seen, bets = collect()
    held = races[races["race_id"].isin(set(book.payouts["race_id"])) & (races["date"] <= LAST)]
    out = ["# 今の方式の、実際に出した通知の成績", "",
           "通知の記録に残っている買い目を、そのまま精算した数。**1〜2か月・少ないレース数なので、良し悪しは言えない。** 現状の説明にだけ使い、新しい方式の形や線を決めるのには使わない。", "",
           "- 母数は、記録の残り始めた日から 2026-12-27 までに行われた、その対象の全レース（パソコンが止まっていて通知が出なかった日も入る）。",
           "- 地方の買い目は、記録に組まで書いてあるものだけ。11月の記録には相手の馬番しか無い日があり、その日は単勝だけを数えた。11月に文面だけで出していた「印の買い目」は、記録に残っていないので入らない。",
           "- 高知ファイナルの行は、専用の買い目（高知ファイナル.json）。ばんえいは3連単の買い目。1点 100 円として数えた。", ""]
    summary, details = [], []
    for target, kind in ((base.GRADED, "地方"), (base.KOCHI_FINAL, "高知ファイナル"), (base.BANEI, "ばんえい"), (base.SOUTH, "地方")):
        inside = races[races["target"] == target]
        known = seen[(seen["kind"] == kind) & seen["race_id"].isin(set(inside["race_id"]))]
        first = inside[inside["race_id"].isin(set(known["race_id"]))]["date"].min()
        universe = held[(held["target"] == target) & (held["date"] >= first)]
        notified = universe[universe["race_id"].isin(set(known["race_id"]))]
        chosen = bets[(bets["kind"] == kind) & bets["race_id"].isin(set(notified["race_id"]))].drop(columns="kind")
        head = [target, f"{first}〜", len(universe), f"{len(notified)}（{common.pct(len(notified) / max(len(universe), 1))}）", f"{chosen['race_id'].nunique()}（{common.pct(chosen['race_id'].nunique() / max(len(universe), 1))}）"]
        if chosen.empty:
            summary.append([*head, "－", "－", "－", "－", "－"])
            continue
        done = money.settle(chosen, book)
        per_race = done[done["stake"] > 0].groupby("race_id")[["stake", "paid"]].sum()
        summary.append([*head, f"{len(done) / done['race_id'].nunique():.1f}", f"{(per_race['paid'] > 0).sum()}（{common.pct((per_race['paid'] > 0).mean())}）", f"{done['stake'].sum():,.0f}", f"{done['paid'].sum():,.0f}",
                        common.pct(done["paid"].sum() / done["stake"].sum())])
        details += [f"## {target}（券種ごと）", "", common.table(["券種", "点数", "的中", "購入額", "払戻", "回収率"], ticket_rows(done)), "",
                    f"払戻のいちばん大きい1点を除いた回収率: {common.pct((done['paid'].sum() - done['paid'].max()) / done['stake'].sum())}。返還 {int(done['refunded'].sum())} 点。", ""]
    out += [common.table(["対象", "記録の期間", "行われたレース", "通知のあったレース", "買い目を出したレース", "平均点数", "的中したレース", "購入額", "払戻", "回収率"], summary), "", *details]
    OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
