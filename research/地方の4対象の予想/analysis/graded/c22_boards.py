"""重点改善で使う、もう見た4つの期間（前・作る・選ぶ・最後）の、レース・馬・組の表を作る。

    python c22_boards.py 14        # 発走 14 分前（前の期間だけは、確定の単勝）
    python c22_boards.py 12

確率は市場だけ（単勝オッズの逆数の割合を、決めた方式と同じ指数で2着・3着へ割り振る）。組は全部の券種を 100 円ずつ買ったものとして精算してあるので、買い方の数え上げは行を選ぶだけになる。
出力は graded/data/seen-races-<時刻>.parquet・seen-horses-<時刻>.parquet・seen-board-<時刻>.parquet。オッズの無い・古いレースは、races に usable = False で残し、馬と組の表には入れない。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import g_blend as blend
import g_common as g
import g_price as price
from c08_board import params_for, sold_map
from g_common import base, common

sys.path.append(str(Path(__file__).resolve().parents[1] / "audit"))

import money  # noqa: E402
import odds  # noqa: E402
import opened  # noqa: E402
import targets  # noqa: E402

PERIODS = ("前", "作る", "選ぶ", "最後")
FIRST_PARAMS = 2020          # 前の期間に使う係数（その年より前だけで決めたもの。前の期間は参考なので、同じ期間の答えを見ている）
KEYS = ["race_id", "ticket", "a", "b", "c"]
SMALL = ("36", "42", "45", "46", "47", "48", "50", "51", "54", "55")          # 1周 1,200m 以下の小回り（c03_features と同じ）


@dataclass(frozen=True)
class Seen:
    """保存した3つの表。"""

    races: pd.DataFrame
    horses: pd.DataFrame
    board: pd.DataFrame

    @classmethod
    def read(cls, moment: str) -> "Seen":
        return cls(*[pd.read_parquet(g.DATA / f"seen-{name}-{moment}.parquet") for name in ("races", "horses", "board")])


def odds_rows(period: str, moment: str) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """（馬の表: race_id・horse_no・win・place_low, 実際に見えていた券種のオッズ, オッズが使えるレース）。"""
    if period == "前":
        horses = odds.entries(base.GRADED, period)[["race_id", "horse_no", "final_win"]].rename(columns={"final_win": "win"})
        horses = horses[horses["win"] > 0].assign(place_low=np.nan)
        return horses, pd.DataFrame(columns=[*KEYS, "odds"]), set(horses["race_id"])
    horses, frames, heads = odds.live(base.GRADED, period, int(moment))
    seen = [horses.assign(ticket=ticket, a=horses["horse_no"], b=0, c=0, odds=horses[column]) for ticket, column in (("単勝", "win"), ("複勝", "place_low"))]
    seen += [frames.assign(ticket="枠連", c=0), odds.live_quinella(base.GRADED, period, int(moment)).assign(ticket="馬連", c=0)]
    return horses[["race_id", "horse_no", "win", "place_low"]], pd.concat([part[[*KEYS, "odds"]] for part in seen], ignore_index=True).dropna(subset=["odds"]), set(heads.loc[~heads["stale"], "race_id"])


def horse_table(period: str, moment: str) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """人気・中央か地方か・結果を付けた馬の表。"""
    live, seen, usable = odds_rows(period, moment)
    entered = odds.entries(base.GRADED, period).assign(is_jra=lambda part: part["base_code"].isin(["1", "2"]))
    table = live.merge(entered[["race_id", "horse_no", "frame", "is_jra", "sex", "age", "jockey_code", "finish", "abnormal", "final_win"]], on=["race_id", "horse_no"]).sort_values(["race_id", "horse_no"]).reset_index(drop=True)
    table["m"] = blend.market(table["win"], table["race_id"])
    table["pop"] = table.groupby("race_id")["m"].rank(ascending=False, method="first").astype(int)
    table["side_rank"] = table.groupby(["race_id", "is_jra"])["m"].rank(ascending=False, method="first").astype(int)          # 中央の中・地方の中での人気
    return table.assign(period=period), seen, usable


def race_table(period: str, horses: pd.DataFrame, usable: set[str], grades: tuple[str, ...]) -> pd.DataFrame:
    """レースごとの条件（買う時刻に分かるものだけ）。中止・結果の欠けは入れない。``grades`` が空なら、格で絞らない。"""
    races = odds.races(base.GRADED, period)
    races = races[races["grade"].isin(grades)] if grades else races
    done = set(pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id"])["race_id"])
    races = races[races["race_id"].isin(done)]
    group = horses.groupby("race_id")
    local = horses[~horses["is_jra"]].groupby("race_id")
    info = pd.DataFrame({"field": group.size(), "jra": group["is_jra"].sum(), "favorite": group["win"].min(), "second": group["win"].apply(lambda part: part.nsmallest(2).iloc[-1]), "best_local": local["pop"].min(), "local_share": local["m"].sum(),
                         "outsiders": horses[horses["pop"] >= 4].groupby("race_id")["m"].sum()})
    out = races[["race_id", "date", "venue", "name", "grade", "age_code", "symbol", "distance", "weight_type"]].merge(info, left_on="race_id", right_index=True, how="left")
    young, mare = out["age_code"].isin(["11", "12"]), out["symbol"].str[1] == "2"
    return out.assign(period=period, usable=out["race_id"].isin(usable), small=out["venue"].isin(SMALL), young=young, mare=mare)


def board_of(horses: pd.DataFrame, seen: pd.DataFrame, sold: dict[str, tuple[str, ...]], year: int) -> pd.DataFrame:
    """1年分の全部の組の、確率（p）と、買う時刻のオッズ（見えない券種は見積もり）。"""
    params = params_for(max(year, FIRST_PARAMS))
    mine, market = [price.tables(horses, "m", sold, tuple(params[name]), column) for name, column in (("powers", "p"), ("market_powers", "q"))]
    table = mine.merge(market, on=KEYS)
    table["guess"] = price.estimate(table, {ticket: np.array(value) for ticket, value in params["curve"].items()})
    table = table.merge(seen, on=KEYS, how="left").rename(columns={"odds": "seen"}).astype({"seen": float})          # 前の期間は全部が欠けなので、型をそろえる
    return table.assign(price=table["seen"].fillna(table["guess"])).drop(columns="q")


def build(moment: str, periods: tuple[str, ...], grades: tuple[str, ...]) -> Seen:
    """``base.DATA`` のレース・オッズ・結果から、3つの表を作る。"""
    sold, book = sold_map(), money.Book.read()
    races, horses, boards = [], [], []
    for period in periods:
        table, seen, usable = horse_table(period, moment)
        info = race_table(period, table, usable, grades)
        table = table[table["race_id"].isin(set(info.loc[info["usable"], "race_id"]))].reset_index(drop=True)
        races.append(info)
        horses.append(table)
        boards += [board_of(part, seen, sold, int(year)) for year, part in table.groupby(table["race_id"].str[:4])]
        print(period, len(info), "レース・オッズが使える", int(info["usable"].sum()), flush=True)
    races, horses, board = [pd.concat(parts, ignore_index=True) for parts in (races, horses, boards)]
    done = money.settle(board.assign(stake=100), book)
    final = price.final_prices(periods).rename(columns={"odds": "final"})
    return Seen(races, horses, done.merge(final, on=KEYS, how="left").merge(races[["race_id", "period"]], on="race_id"))


def main() -> None:
    common.lower_priority()
    opened.confirm(base.GRADED)
    moment = sys.argv[1]
    seen = build(moment, PERIODS, targets.EXCHANGE_GRADES)          # 対象に加えた格の無い重賞は、混ぜない
    for name, table in (("races", seen.races), ("horses", seen.horses), ("board", seen.board)):
        table.to_parquet(g.DATA / f"seen-{name}-{moment}.parquet", index=False)
    print(seen.board.groupby(["period", "ticket"]).size().unstack().to_string())
    print(seen.board.groupby(["period", "ticket"])["seen"].apply(lambda part: part.notna().mean()).unstack().round(2).to_string())


if __name__ == "__main__":
    main()
