"""買い目の精算（9券種）。返還・同じ枠の返還・特払・同着・発売の無い券種を、決まりどおりに扱う。成績の集計は前の研究の settle.py を使う。

買い目の表: race_id・ticket・a・b・c・stake（円）。枠連・枠単の a・b は枠番。順番の無い券種は、どの順で渡してもよい。
- 発売の無い券種の買い目が1つでもあれば、止める（候補に入れてはいけないので、黙って捨てない）。
- 返還: 馬番の券種は、取消・除外の馬を含む組。枠の券種は、その枠が無くなった組と、同じ枠どうしで片方がいなくなった組。返した額は買った額に入れず、点数を別に数える。
- 特払（だれも当てていない）: その券種を買った全部の組に、決められた額を払う。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import base

KEYS = ["race_id", "ticket", "a", "b", "c"]
NOT_RUN = ("1", "2", "3")          # 異常区分: 出走取消・発走除外・競走除外
PRICED_FROM = "2019"              # 確定オッズの表が始まる年


@dataclass(frozen=True)
class Book:
    """精算に使う表（払戻・返還・発売の有無）。"""

    payouts: pd.DataFrame
    refunds: pd.DataFrame
    sold: pd.DataFrame

    @classmethod
    def read(cls) -> "Book":
        payouts, refunds, sold, entries = [pd.read_parquet(base.DATA / f"{name}.parquet") for name in ("payouts", "refunds", "sold", "entries")]
        return cls(payouts, with_frames(refunds, entries), really_sold(sold, payouts, final_races()))


def with_frames(refunds: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """返還の馬から、枠の返還（その枠の馬が全部いなくなった）と同じ枠どうしの返還（残りが1頭になった）を補う。元の払戻の表では、枠の印が欠けていることがある（監査で確かめた）。"""
    gone = refunds[refunds["kind"] == "馬"].rename(columns={"number": "horse_no"})[["race_id", "horse_no"]].drop_duplicates().assign(refunded=True)
    field = entries.loc[entries["race_id"].isin(set(gone["race_id"])), ["race_id", "horse_no", "frame", "abnormal"]].merge(gone, on=["race_id", "horse_no"], how="left")
    field["refunded"] = field["refunded"].eq(True)
    field["left"] = ~field["refunded"] & ~field["abnormal"].isin(NOT_RUN)
    frames = field.groupby(["race_id", "frame"], as_index=False).agg(refunded=("refunded", "sum"), left=("left", "sum")).rename(columns={"frame": "number"})
    frames = frames[frames["refunded"] > 0]
    whole, same = frames[frames["left"] == 0].assign(kind="枠"), frames[(frames["left"] == 1)].assign(kind="同枠")
    return pd.concat([refunds, *[part[["race_id", "number", "kind"]] for part in (whole, same)]], ignore_index=True).drop_duplicates()


def really_sold(sold: pd.DataFrame, payouts: pd.DataFrame, priced: dict[str, set[str]]) -> pd.DataFrame:
    """払戻のあるレースなのに、その券種の払戻も確定オッズも無ければ「発売なし」に直す（発売の取りやめが、目印に出ていないことがある）。"""
    finished, paid = set(payouts["race_id"]), set(zip(payouts["race_id"], payouts["ticket"]))
    fake = [flag == 1 and race in finished and (race, ticket) not in paid and ticket in priced and race >= PRICED_FROM and race not in priced[ticket]
            for race, ticket, flag in zip(sold["race_id"], sold["ticket"], sold["sold"])]
    return sold.assign(sold=np.where(fake, 0, sold["sold"]))


def final_races() -> dict[str, set[str]]:
    """券種 → 確定オッズのあるレース（枠の券種だけ。発売の取りやめが起きるのは枠だけ）。"""
    return {ticket: set(pd.read_parquet(base.DATA / f"final-{ticket}.parquet", columns=["race_id"])["race_id"].unique()) for ticket in base.FRAME_TICKETS}


def normalized(bets: pd.DataFrame) -> pd.DataFrame:
    """順番の無い券種の番号を小さい順にそろえ、同じ組が2回あれば賭け金を足す。"""
    out = bets.copy()
    for column in ("a", "b", "c"):
        out[column] = out[column].fillna(0).astype("int64") if column in out else 0
    unordered = out["ticket"].isin(base.UNORDERED).to_numpy()
    size = out["ticket"].map(base.SIZE).to_numpy()
    triple = out[["a", "b", "c"]].to_numpy()
    swap = unordered & (size == 2) & (triple[:, 0] > triple[:, 1])
    triple[swap, :2] = triple[swap, 1::-1]
    trio = unordered & (size == 3)
    triple[trio] = np.sort(triple[trio], axis=1)
    out[["a", "b", "c"]] = triple
    others = {name: "first" for name in out.columns if name not in (*KEYS, "stake")}
    return out.groupby(KEYS, as_index=False, sort=False).agg({"stake": "sum", **others})


def settle(bets: pd.DataFrame, book: Book) -> pd.DataFrame:
    """買い目に ``refunded``・``refunded_stake``・``payout``（100円あたり）・``paid``（円）を足す。返還の買い目は ``stake`` を 0 にする。"""
    out = normalized(bets)
    check_sold(out, book)
    hit = book.payouts[book.payouts["a"] > 0]
    out = out.merge(hit[[*KEYS, "payout"]], on=KEYS, how="left")
    special = book.payouts[book.payouts["a"] == 0].set_index(["race_id", "ticket"])["payout"]
    if len(special):
        extra = special.reindex(pd.MultiIndex.from_frame(out[["race_id", "ticket"]])).to_numpy()
        out["payout"] = out["payout"].fillna(pd.Series(extra, index=out.index))
    out["payout"] = out["payout"].fillna(0.0).astype(float)
    refunded = refund_mask(out, book.refunds)
    out["refunded"] = refunded
    out["refunded_stake"] = np.where(refunded, out["stake"], 0).astype(float)
    out["stake"] = np.where(refunded, 0, out["stake"]).astype(float)
    out["paid"] = out["payout"] * out["stake"] / 100.0
    return out


def check_sold(bets: pd.DataFrame, book: Book) -> None:
    on_sale = book.sold[book.sold["sold"] == 1]
    known = pd.MultiIndex.from_frame(on_sale[["race_id", "ticket"]])
    missing = bets.loc[~pd.MultiIndex.from_frame(bets[["race_id", "ticket"]]).isin(known), ["race_id", "ticket"]].drop_duplicates()
    if len(missing):
        raise ValueError(f"発売の無い券種の買い目があります（{len(missing)} 件）: {missing.head(5).to_dict('records')}")


def refund_mask(bets: pd.DataFrame, refunds: pd.DataFrame) -> np.ndarray:
    gone = {kind: set(zip(part["race_id"], part["number"].astype(int))) for kind, part in refunds.groupby("kind")}
    races = {race for some in gone.values() for race, _ in some}
    mask = np.zeros(len(bets), dtype=bool)
    suspect = np.flatnonzero(bets["race_id"].isin(races).to_numpy())
    for row, race, ticket, a, b, c in zip(suspect, *[bets[name].to_numpy()[suspect] for name in KEYS]):
        if ticket in base.FRAME_TICKETS:
            mask[row] = any((race, int(no)) in gone.get("枠", ()) for no in (a, b)) or (a == b and (race, int(a)) in gone.get("同枠", ()))
        else:
            mask[row] = any((race, int(no)) in gone.get("馬", ()) for no in (a, b, c) if no)
    return mask
