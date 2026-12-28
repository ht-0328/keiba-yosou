"""最後の評価の買い目を、元の払戻の表の組番の文字から、別のやり方（plain_settle）で1点ずつ精算し直す。着順の表とも突き合わせる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m09_final_settle.py" ばんえい 高知ファイナル
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import a02_settlement  # noqa: E402
import base  # noqa: E402
import money  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import plain_settle  # noqa: E402


def books(races: list[str]) -> dict[str, plain_settle.Race]:
    paid = a02_settlement.raw_payouts(races)
    horses = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "abnormal"], filters=[("race_id", "in", races)])
    refunds = pd.read_parquet(base.DATA / "refunds.parquet", filters=[("race_id", "in", races)])
    back = refunds[refunds["kind"] == "馬"].groupby("race_id")["number"].agg(lambda some: set(map(int, some)))
    out = {}
    for race, part in horses.groupby("race_id"):
        gone = set(part.loc[part["abnormal"].isin(plain_settle.GONE), "horse_no"].astype(int))
        out[race] = plain_settle.Race(paid[race], dict(zip(part["horse_no"].astype(int), part["frame"].astype(int))), gone, back.get(race, set()))
    return out


def should_win(ticket: str, numbers: tuple[int, ...], places: dict[int, int], heads: int) -> bool:
    """着順だけから見て、当たりのはずか（同着も、そのままの着順で見る）。"""
    ranks = [places.get(number, 99) for number in numbers if number]
    if ticket == "単勝":
        return ranks[0] == 1
    if ticket == "複勝":
        return ranks[0] <= (3 if heads >= 8 else 2)
    if ticket == "馬単":
        return ranks[0] == 1 and (ranks[1] == 2 or ranks[1] == 1)
    if ticket == "3連単":
        return ranks == sorted(ranks) and ranks[0] == 1 and max(ranks) <= 3
    return max(ranks) <= {"馬連": 2, "ワイド": 3, "3連複": 3}[ticket]


def check(target: str, minutes: int) -> None:
    bets = pd.read_parquet(base.DATA / f"bets-{target}-最後-K{minutes}.parquet")
    races = sorted(bets["race_id"].unique())
    book = books(races)
    keys = list(bets[["race_id", "ticket", "a", "b", "c", "stake"]].astype({"a": int, "b": int, "c": int}).itertuples(index=False, name=None))
    mine = pd.DataFrame([(plain_settle.is_refund(ticket, (a, b, c), book[race]), plain_settle.payout(ticket, (a, b, c), book[race]) * stake / 100) for race, ticket, a, b, c, stake in keys], columns=["refund", "back"])
    bought, paid = float(bets["stake"].to_numpy()[~mine["refund"].to_numpy()].sum()), float(mine.loc[~mine["refund"], "back"].sum())
    done = money.settle(bets, money.Book.read())
    print(f"{target} {minutes} 分前: {len(races)} レース・{len(bets)} 点・買った額 {bought:,.0f}・払戻 {paid:,.0f}・回収率 {paid / bought:.1%}・返還 {int(mine['refund'].sum())} 点・当たり {int((mine['back'][~mine['refund']] > 0).sum())} 点／"
          f"money.py: 買った額 {done['stake'].sum():,.0f}・払戻 {done['paid'].sum():,.0f}・返還 {int(done['refunded'].sum())} 点")
    empty = [race for race in races if not book[race].paid]
    entries = pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "in", races)])
    ran = entries[~entries["abnormal"].isin(plain_settle.GONE)]
    places = {race: dict(zip(part["horse_no"].astype(int), pd.to_numeric(part["finish"], errors="coerce").replace(0, 99).fillna(99).astype(int))) for race, part in ran.groupby("race_id")}
    odd = [key for key, back in zip(keys, mine["back"]) if key[1] not in base.FRAME_TICKETS and (back > 0) != should_win(key[1], key[2:5], places[key[0]], len(places[key[0]]))]
    ties = {race for race, some in places.items() if any(list(some.values()).count(rank) > 1 for rank in (1, 2, 3))}
    twice = int(bets.duplicated(["race_id", "ticket", "a", "b", "c"]).sum())
    print(f"   払戻の無いレースの買い目 {len(empty)}・着順と払戻の食い違い {len(odd)} {odd[:4]}・3着までに同着のあるレース {len(ties)}・同じ買い目の重なり {twice}・いなくなった馬のいるレース {sum(bool(one.gone) for one in book.values())}")


def main() -> None:
    for target in sys.argv[1:]:
        opened.confirm(target)
        for minutes in (14, 12):
            check(target, minutes)


if __name__ == "__main__":
    main()
