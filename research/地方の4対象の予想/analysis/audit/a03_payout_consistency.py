"""払戻・返還・発売の表を、着順・異常区分・確定オッズと突き合わせる（最後の評価の期間は使わない）。

    uv run python "research/地方の4対象の予想/analysis/audit/a03_payout_consistency.py"

1. 着順から作った的中の組と、払戻の表の組が同じか（9券種。同着を含む）。
2. 複勝の対象の頭数（何着まで払うか）が、発売のときの頭数・発走の頭数のどちらで決まっているか。
3. 返還の枠・同枠の印が、いなくなった馬から考えた枠の返還と合うか。
4. 発売の有無が、確定オッズと払戻の有無に合うか。
"""

from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
from plain_settle import GONE  # noqa: E402

FROM = "2019-01-01"


def winners(order: list[tuple[int, int, int]], places: int) -> set[tuple]:
    """着順（着・馬番・枠番）から、的中の組の全部。``places`` は複勝の対象の着。"""
    out: set[tuple] = {("複勝", horse, 0, 0) for rank, horse, _ in order if rank <= places}
    out |= {("単勝", horse, 0, 0) for rank, horse, _ in order if rank == 1}
    top = [item for item in order if item[0] <= 3]
    for picks in permutations(top, 3):
        ranks = [item[0] for item in picks]
        if ranks != sorted(ranks) or [1 + sum(other[0] < item[0] for other in order) for item in picks] != ranks:
            continue
        x, y, z = [item[1] for item in picks]
        if _is_finish(ranks, order):
            out |= {("3連単", x, y, z), ("3連複", *sorted((x, y, z)))}
    for first, second in permutations([item for item in order if item[0] <= 3], 2):
        if first[0] == 1 and second[0] <= 2 and (second[0] == 1 or sum(item[0] == 1 for item in order) == 1):
            out |= {("馬単", first[1], second[1], 0), ("馬連", *sorted((first[1], second[1])), 0), ("枠単", first[2], second[2], 0), ("枠連", *sorted((first[2], second[2])), 0)}
    for first, second in permutations(top, 2):
        if not (first[0] == second[0] == 3):          # 3着の同着どうしのワイドは当たりにならない
            out.add(("ワイド", *sorted((first[1], second[1])), 0))
    return out


def _is_finish(ranks: list[int], order: list[tuple[int, int, int]]) -> bool:
    """3頭の着の並びが、1・2・3着の席を埋める並びか（同着の頭数ぶんだけ席が埋まる）。"""
    counts = {rank: sum(item[0] == rank for item in order) for rank in set(ranks)}
    seats, left = [], 3
    for rank in sorted({item[0] for item in order}):
        take = min(left, counts.get(rank, sum(item[0] == rank for item in order)))
        seats += [rank] * take
        left -= take
        if not left:
            break
    return ranks == seats


def main() -> None:
    common.lower_priority()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] != base.OTHER) & races["date"].between(FROM, "2026-03-31")]
    payouts, refunds, sold = [pd.read_parquet(base.DATA / f"{name}.parquet") for name in ("payouts", "refunds", "sold")]
    entries = pd.read_parquet(base.DATA / "entries.parquet")
    held = races[races["race_id"].isin(set(payouts["race_id"]))]
    entries = entries[entries["race_id"].isin(set(held["race_id"]))]
    paid = payouts[payouts["a"] > 0]
    paid_sets = paid.assign(key=list(zip(paid["ticket"], paid["a"], paid["b"], paid["c"]))).groupby("race_id")["key"].agg(set)
    on_sale = sold[sold["sold"] == 1].groupby("race_id")["ticket"].agg(set)
    rows = []
    for race_id, part in entries.groupby("race_id"):
        order = [(int(rank), int(horse), int(frame)) for rank, horse, frame in zip(part["finish"].fillna(0), part["horse_no"], part["frame"]) if rank and rank > 0]
        got, sale = paid_sets[race_id], on_sale.get(race_id, set())
        entered, gone = len(part), int(part["abnormal"].isin(GONE).sum())
        placed = {key[1] for key in got if key[0] == "複勝"}
        places = max((rank for rank, horse, _ in order if horse in placed), default=0)
        want = {key for key in winners(order, places) if key[0] in sale}
        rows.append({"race_id": race_id, "entered": entered, "started": entered - gone, "places": places, "missing": sorted(want - got), "extra": sorted(got - want), "複勝の発売": "複勝" in sale, "special": any(True for _ in ())})
    table = pd.DataFrame(rows).merge(races[["race_id", "target", "date", "name"]], on="race_id")
    bad = table[table["missing"].map(bool) | table["extra"].map(bool)]
    print(f"1. {len(table):,} レースのうち、着順から作った的中と払戻が合わないレース: {len(bad)}")
    print(bad[["race_id", "target", "entered", "started", "missing", "extra"]].head(25).to_string())
    back = refunds[refunds["kind"] == "馬"].groupby("race_id").size()
    table["at_sale"] = table["started"] + table["race_id"].map(back).fillna(0).astype(int)
    print("2. 複勝の対象の着（発売のときの頭数・発走の頭数ごと、9頭以下）")
    print(table[table["at_sale"] <= 9].groupby(["at_sale", "started", "複勝の発売", "places"]).size().to_string())
    print("3. 返還の枠の印"); frame_refunds(entries, refunds, races)
    print("4. 発売の有無と、確定オッズ・払戻"); sale_check(held, sold, payouts)


def frame_refunds(entries: pd.DataFrame, refunds: pd.DataFrame, races: pd.DataFrame) -> None:
    keys = {kind: set(zip(part["race_id"], part["number"].astype(int))) for kind, part in refunds.groupby("kind")}
    member = entries.assign(back=[(race, int(no)) in keys["馬"] for race, no in zip(entries["race_id"], entries["horse_no"])], ran=~entries["abnormal"].isin(GONE))
    frames = member.groupby(["race_id", "frame"]).agg(n=("ran", "size"), ran=("ran", "sum"), back=("back", "sum")).reset_index()
    frames = frames[frames["back"] > 0]
    want = {"枠": set(zip(frames.loc[frames["ran"] == 0, "race_id"], frames.loc[frames["ran"] == 0, "frame"].astype(int))),
            "同枠": set(zip(frames.loc[(frames["ran"] == 1), "race_id"], frames.loc[(frames["ran"] == 1), "frame"].astype(int)))}
    sold = pd.read_parquet(base.DATA / "sold.parquet")
    ids = set(entries["race_id"]) & set(sold.loc[sold["ticket"].eq("枠連") & sold["sold"].eq(1), "race_id"])          # 枠の券種を売ったレースだけ
    target = races.set_index("race_id")["target"]
    for kind in ("枠", "同枠"):
        got = {key for key in keys[kind] if key[0] in ids}
        needed = {key for key in want[kind] if key[0] in ids}
        short, over = needed - got, got - needed
        print(f"  {kind}: 印 {len(got)}・馬から考えた返還 {len(needed)}・印が足りない {len(short)}（{pd.Series([target[race] for race, _ in short], dtype=object).value_counts().to_dict()}）・印が余る {len(over)} {sorted(over)[:4]}")


def sale_check(held: pd.DataFrame, sold: pd.DataFrame, payouts: pd.DataFrame) -> None:
    for ticket in base.TICKETS:
        sale = set(sold.loc[(sold["ticket"] == ticket) & (sold["sold"] == 1), "race_id"]) & set(held["race_id"])
        odds = set(pd.read_parquet(base.DATA / f"final-{ticket}.parquet", columns=["race_id"])["race_id"]) & set(held["race_id"])
        paid = set(payouts.loc[payouts["ticket"] == ticket, "race_id"]) & set(held["race_id"])
        print(f"  {ticket}: 発売 {len(sale):,}・オッズあり {len(odds):,}・払戻あり {len(paid):,}・発売なのに払戻なし {len(sale - paid)} {sorted(sale - paid)[:3]}・発売なしなのに払戻あり {len(paid - sale)} {sorted(paid - sale)[:3]}・発売なのにオッズなし {len(sale - odds)}・発売なしなのにオッズあり {len(odds - sale)}")


if __name__ == "__main__":
    main()
