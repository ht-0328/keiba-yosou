"""重点改善で、買い方の成績を「組の表（c22_boards.py）の行を選ぶだけ」で数える部品。

買い目の表は、組の表の行（race_id・ticket・a・b・c・stake・paid・payout）をそのまま使う。どの組も 100 円で精算してあるので、金額を変えるときは stake と paid に同じ数を掛ける。
どの形も全レースで買い目を出す: その形の買い目が無いレース（オッズが使えない・その券種を売っていない）は、決めた方式（複勝1点）の買い目で埋める。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import g_common as g
from c22_boards import PERIODS, Seen
from g_common import base, common

import money

RATE = {"単勝": 0.80, "複勝": 0.80, "枠連": 0.75, "枠単": 0.75, "馬連": 0.75, "馬単": 0.75, "ワイド": 0.75, "3連複": 0.725, "3連単": 0.725}          # 売上から戻す割合
ORDERED = ("馬単", "3連単")
COLUMNS = ["race_id", "stake", "paid", "payout"]
LINE = 0.50          # 決めた方式の、複勝の確率の線（strategy.LINE と同じ）
ROUNDS = 2000


def marked(seen: Seen) -> pd.DataFrame:
    """組の表に、◎（いちばん売れている馬）のいる着順と、地方の馬の数・いる着順の印を付ける。枠の券種の ◎ は、◎ のいる枠。"""
    board = seen.board.copy()
    head = seen.horses[seen.horses["pop"] == 1].set_index("race_id")
    framed = board["ticket"].isin(base.FRAME_TICKETS).to_numpy()
    top = np.where(framed, board["race_id"].map(head["frame"]), board["race_id"].map(head["horse_no"]))
    local = seen.horses.assign(local=~seen.horses["is_jra"].astype(bool)).set_index(["race_id", "horse_no"])["local"]
    for column in ("a", "b", "c"):
        board[f"top_{column}"] = board[column].to_numpy() == top
        side = local.reindex(pd.MultiIndex.from_frame(board[["race_id", column]])).fillna(False).to_numpy(bool)
        board[f"local_{column}"] = side & ~framed
    board["locals"] = board[["local_a", "local_b", "local_c"]].sum(axis=1)
    board["framed"] = framed
    return board


def place_rule(board: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """決めた方式の選び方（複勝の確率が線以上の馬の中で期待値の順、いなければ確率の順）。（全部の馬の並べる値, 選んだ1頭の行）。"""
    place = board[board["ticket"] == "複勝"].copy()
    place["order"] = np.where(place["p"] >= LINE, 10 + place["p"] * place["price"], place["p"])
    return place, place.sort_values(["race_id", "order"], ascending=[True, False], kind="stable").drop_duplicates("race_id")


def current(seen: Seen, moment: str) -> pd.DataFrame:
    """決めた方式（複勝1点）の、全レースの買い目と精算。前の期間は、同じ決まりを確定の単勝に当てたもの。"""
    place, mine = place_rule(seen.board)
    kept = [pd.read_parquet(base.REPORTS / "data" / f"bets-交流重賞-{period}-K{moment}.parquet") for period in PERIODS[1:]]
    kept = pd.concat(kept, ignore_index=True)
    kept = kept[kept["race_id"].isin(set(seen.races["race_id"]))]
    both = kept[kept["kind"] == "通常"].merge(place[["race_id", "a", "order"]], on=["race_id", "a"]).merge(mine[["race_id", "order"]], on="race_id", suffixes=("", "_best"))
    if len(both) != (kept["kind"] == "通常").sum() or (both["order_best"] - both["order"]).abs().max() > 1e-9:          # 期待値がまったく同じ2頭のどちらを買うかだけは、違ってよい
        raise ValueError("組の表から選び直した複勝が、決めた方式の買い目と違う")
    done = money.settle(kept[["race_id", "ticket", "a", "b", "c", "stake"]], money.Book.read())
    early = mine[mine["period"] == PERIODS[0]]
    return pd.concat([early[["ticket", "a", "b", "c", *COLUMNS]], done[["ticket", "a", "b", "c", *COLUMNS]]], ignore_index=True)


def ranked(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """``column`` の高い順に、レースの中で 1 から番号（n）を付ける。同じ値なら番号の小さい組が先。"""
    out = table.sort_values(["race_id", column, "a", "b", "c"], ascending=[True, False, True, True, True], kind="stable")
    return out.assign(n=out.groupby("race_id").cumcount() + 1)


def filled(bets: pd.DataFrame, races: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """期間の全レースの買い目。形の買い目が無いレースは、決めた方式の買い目で埋める（どの形も、必ず買い目を出す）。"""
    wanted = set(races["race_id"])
    own = bets[bets["race_id"].isin(wanted)]
    rest = now[now["race_id"].isin(wanted - set(own["race_id"]))]
    return pd.concat([own[COLUMNS].assign(own=True), rest[COLUMNS].assign(own=False)], ignore_index=True)


def measure(bets: pd.DataFrame, races: pd.DataFrame, now: pd.DataFrame, rounds: int = ROUNDS) -> dict[str, float]:
    """1つの期間の成績。``races`` はその期間の全レース。上位5件を除く = 払戻の大きい5点の払戻だけを 0 にする（買った額はそのまま）。"""
    whole = filled(bets, races, now)
    bought = whole[whole["stake"] > 0]
    per = bought.groupby("race_id").agg(stake=("stake", "sum"), paid=("paid", "sum"), points=("stake", "size")).reindex(races.sort_values("date")["race_id"]).fillna(0.0)
    stake, paid = per["stake"].to_numpy(), per["paid"].to_numpy()
    hit = paid > 0
    low, high = g.boot_rate(paid, stake, rounds)
    left = bought["paid"].sum() - bought["paid"].nlargest(5).sum()
    return {"レース": len(races), "自分の形で買ったレース": int(whole.loc[whole["own"], "race_id"].nunique()), "点数": per["points"].mean(), "当たり": int(hit.sum()), "的中率": hit.mean(), "買った額": stake.sum(), "回収率": paid.sum() / stake.sum(),
            "下": low, "上": high, "上位5件除き": left / stake.sum(), "当たっても赤字": (paid[hit] < stake[hit]).mean() if hit.any() else np.nan, "当たって同額": (paid[hit] == stake[hit]).mean() if hit.any() else np.nan}


def periods(bets: pd.DataFrame, seen: Seen, now: pd.DataFrame, rounds: int = ROUNDS) -> dict[str, dict[str, float]]:
    return {period: measure(bets, part, now, rounds) for period, part in seen.races.groupby("period", sort=False)}


def cell(value: dict[str, float], wide: bool = True) -> str:
    """表の1欄: 回収率（幅・上位5件除き）。"""
    if not value or value["回収率"] != value["回収率"]:
        return "－"
    text = common.pct(value["回収率"])
    return text + (f"（{value['下'] * 100:.0f}〜{value['上'] * 100:.0f}・除き{value['上位5件除き'] * 100:.0f}）" if wide else "")
