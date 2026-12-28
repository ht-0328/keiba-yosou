"""money.py の精算を、plain_settle.py（別のやり方）と突き合わせる。

    uv run python "research/地方の4対象の予想/analysis/audit/a02_settlement.py"

取り上げるレース: 4対象の、返還・同着・少頭数（7頭以下）・枠のゾロ目の決着・特払のあるレースの全部と、対象ごとに無作為の 300 レース。最後の評価の期間は使わない。
1レースにつき、発売のある券種の、出馬表の全部の馬・枠から作れる組を全部買ったことにして、1点ずつ比べる。
"""

from __future__ import annotations

import sys
from itertools import combinations, permutations, product
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import plain_settle  # noqa: E402

RID = '''"開催年" || "開催月日" || "競馬場コード" || "開催回[第N回]" || "開催日目[N日目]" || "レース番号"'''
SEED, SAMPLE = 1228, 300


def raw_payouts(rids: list[str]) -> dict[str, dict[tuple[str, str], int]]:
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads = 4")
    con.register("chosen", pd.DataFrame({"rid": rids}))
    out: dict[str, dict[tuple[str, str], int]] = {rid: {} for rid in rids}
    for ticket in base.TICKETS:
        key = "馬番" if base.SIZE[ticket] == 1 else "組番"
        for rid, number, yen in con.execute(f'SELECT {RID} AS rid, trim("{key}"), CAST("払戻金" AS BIGINT) FROM "hr__{ticket}払戻" WHERE {RID} IN (SELECT rid FROM chosen) AND TRY_CAST("払戻金" AS BIGINT) > 0').fetchall():
            out[rid][(ticket, number)] = yen
    return out


def all_bets(race_id: str, frame: dict[int, int], sold: set[str]) -> list[tuple]:
    horses, frames = sorted(frame), sorted(set(frame.values()))
    makers = {"単勝": combinations(horses, 1), "複勝": combinations(horses, 1), "馬連": combinations(horses, 2), "ワイド": combinations(horses, 2), "馬単": permutations(horses, 2),
              "3連複": combinations(horses, 3), "3連単": permutations(horses, 3), "枠単": product(frames, frames),
              "枠連": (pair for pair in product(frames, frames) if pair[0] <= pair[1])}
    return [(race_id, ticket, *(tuple(pick) + (0, 0))[:3], 100) for ticket, picks in makers.items() if ticket in sold for pick in picks]


def choose(races: pd.DataFrame, entries: pd.DataFrame, book: money.Book) -> dict[str, set[str]]:
    """種類ごとの、調べるレース。"""
    ran = entries[~entries["abnormal"].isin(plain_settle.GONE)]
    field_size = ran.groupby("race_id").size()
    winners = book.payouts.groupby(["race_id", "ticket"]).size()
    several = winners[[(ticket not in ("複勝", "ワイド")) and count > 1 for (_, ticket), count in winners.items()]]
    frames = book.payouts[book.payouts["ticket"].eq("枠連") & (book.payouts["a"] == book.payouts["b"]) & (book.payouts["a"] > 0)]
    known = set(races["race_id"])
    picks = {"返還": set(book.refunds["race_id"]), "同着": set(several.index.get_level_values(0)), "7頭以下": set(field_size[field_size <= 7].index),
             "枠のゾロ目": set(frames["race_id"]), "特払": set(book.payouts.loc[book.payouts["a"] == 0, "race_id"]),
             "無作為": {race for _, part in races.groupby("target") for race in part.sample(min(SAMPLE, len(part)), random_state=SEED)["race_id"]}}
    limit = {name: sorted(found & known) for name, found in picks.items()}
    return {name: set(found) if name == "無作為" else set(pd.Series(found).sample(min(len(found), 400), random_state=SEED)) if found else set() for name, found in limit.items()}


def main() -> None:
    common.lower_priority()
    book = money.Book.read()
    races = pd.read_parquet(base.DATA / "races.parquet")
    races = races[(races["target"] != base.OTHER) & (races["date"] < base.FINAL_FROM) & races["race_id"].isin(set(book.payouts["race_id"]))]
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "abnormal"])
    entries = entries[entries["race_id"].isin(set(races["race_id"]))]
    picks = choose(races, entries, book)
    print({name: len(found) for name, found in picks.items()}, flush=True)
    chosen = sorted(set().union(*picks.values()))
    paid, on_sale = raw_payouts(chosen), book.sold[book.sold["sold"] == 1].groupby("race_id")["ticket"].agg(set)
    refund_horses = book.refunds[book.refunds["kind"] == "馬"].groupby("race_id")["number"].agg(set)
    bets, answers, unlike = [], [], []
    for race_id, part in entries[entries["race_id"].isin(chosen)].groupby("race_id"):
        frame = dict(zip(part["horse_no"].astype(int), part["frame"].astype(int)))
        gone = set(part.loc[part["abnormal"].isin(plain_settle.GONE), "horse_no"].astype(int))
        # 発売のあとでいなくなった馬だけが返還になる。出馬表の異常区分だけでは発売の前後が分からないので、返還の印のある馬に限り、印と食い違う所は別に数える
        back = set(refund_horses.get(race_id, set()))
        if back - gone:
            unlike.append((race_id, sorted(back), sorted(gone)))
        race = plain_settle.Race(paid[race_id], frame, gone, back)
        rows = all_bets(race_id, frame, on_sale.get(race_id, set()))
        bets += rows
        answers += [plain_settle.payout(row[1], row[2:5], race) for row in rows]
    table = pd.DataFrame(bets, columns=[*money.KEYS, "stake"])
    done = money.settle(table, book)
    done["mine"] = done.merge(table.assign(mine=answers), on=money.KEYS, how="left")["mine"].to_numpy()
    done["theirs"] = done["paid"] + done["refunded_stake"]
    wrong = done[done["mine"] != done["theirs"]]
    print(f"{done['race_id'].nunique():,} レース・{len(done):,} 点を比べた。食い違い {len(wrong):,} 点（{wrong['race_id'].nunique()} レース）。返還の印があるのに走った馬のいるレース {len(unlike)}: {unlike[:5]}")
    print(wrong.groupby("ticket").agg(点=("mine", "size"), レース=("race_id", "nunique")).to_string())
    print(wrong[[*money.KEYS, "mine", "theirs"]].head(30).to_string())
    for name, found in picks.items():
        part = done[done["race_id"].isin(found)]
        print(f"{name}: {part['race_id'].nunique()} レース・{len(part):,} 点・食い違い {(part['mine'] != part['theirs']).sum()}・返還の点 {int(part['refunded'].sum())}")
    wrong.to_csv(base.REPORTS / "audit" / "精算の食い違い.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
