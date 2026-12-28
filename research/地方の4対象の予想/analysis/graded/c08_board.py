"""レースごとの「盤」を作る: 全部の組の、当たる確率（自分の予想 p・市場 q）と、買う時刻のオッズ（無い券種は見積もり）。

    python c08_board.py 14            # 発走 14 分前（手元に断面のあるレースだけ）
    python c08_board.py 確定          # 確定オッズ（参考。買う時刻の断面がまだ無い年を見るため）
    python c08_board.py 14 最後       # evaluate_final.py が使う

勝つ確率は g_shift（年ごとに、その年より前だけで学んだもの）。2着3着の割り振りと値段の式も、その年より前の交流重賞だけで決める。
市場だけの確率で組む形（基準）のために、市場の確率に同じ割り振りを当てた pm も並べる。
出力は graded/data/board-<時刻>[-最後].parquet と horses-<時刻>[-最後].parquet、係数は params-<年>.json。
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import g_blend as b
import g_common as g
import g_price as price
import g_shift as shift
from g_common import base, common

import money
import odds
import targets


def sold_map() -> dict[str, tuple[str, ...]]:
    """発売している券種（レースごと）。取りやめの直しは money.py と同じ。"""
    sold = money.Book.read().sold
    sold = sold[sold["sold"] == 1]
    return {race: tuple(part) for race, part in sold.groupby("race_id")["ticket"]}


def ability(tag: str = "") -> pd.DataFrame:
    table = pd.read_parquet(g.DATA / f"ability{tag}.parquet")
    return table.rename(columns={"frame_no": "frame"})


def priced_tables(table: pd.DataFrame, sold: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """2019 年からの交流重賞の、市場の割り振り q と確定オッズを並べた表（値段の式の材料。年ごとに前だけを切って使う）。"""
    path = g.DATA / "priced.parquet"
    if g.stale(path, g.DATA / "ability.parquet"):
        prices = price.final_prices(("前", "作る", "選ぶ"))
        known = b.prepare(table[table["race_id"].isin(set(prices["race_id"]))], "final_win")
        price.tables(known, "m", sold, price.MARKET_POWERS, "q").merge(prices, on=["race_id", "ticket", "a", "b", "c"]).to_parquet(path, index=False)
    return pd.read_parquet(path)


def params_for(year: int) -> dict[str, object]:
    """その年より前の交流重賞（確定オッズと着順）だけで決める係数。最後の評価と本番の 2026 年も、2025 年末までで決めた同じものを使う。

    使うのはダートグレードの交流重賞だけ（決めた方式を作ったときと同じ）。格の無い交流重賞が対象に加わっても、係数と買い目は変わらない。
    """
    path = g.DATA / f"params-{year}.json"
    if not g.stale(path, g.DATA / "ability.parquet"):
        return json.loads(path.read_text(encoding="utf-8"))
    table, sold = ability(), sold_map()
    table = table[table["grade_code"].isin(targets.EXCHANGE_GRADES)]
    past = b.prepare(table[(table["race_date"] < f"{year}-01-01") & table["ran"]], "final_win")
    priced = priced_tables(table, sold)
    curve = price.fit_curve(priced[priced["race_id"].str[:4].astype(int) < year])
    params = {"powers": [round(value, 2) for value in price.fit_powers(past, "m")], "market_powers": price.MARKET_POWERS, "curve": {ticket: value.round(6).tolist() for ticket, value in curve.items()}}
    path.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(year, params["powers"], flush=True)
    return params


def rows_at(moment: str, period: str, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """その時刻の馬の表（win・place_low が付く）と、その時刻に実際に見えている券種のオッズの表。"""
    if moment == "確定":
        prices = pd.concat([odds.final(ticket, base.GRADED, period).assign(ticket=ticket) for ticket in ("単勝", "複勝", "枠連", "馬連")], ignore_index=True)
        horses = prices[prices["ticket"] == "単勝"][["race_id", "a", "odds"]].rename(columns={"a": "horse_no", "odds": "win"})
        seen = prices[["race_id", "ticket", "a", "b", "c", "odds"]]
    else:
        horses, frames, _ = odds.live(base.GRADED, period, int(moment))
        seen = [horses.assign(ticket="単勝", a=horses["horse_no"], b=0, c=0, odds=horses["win"]), horses.assign(ticket="複勝", a=horses["horse_no"], b=0, c=0, odds=horses["place_low"]), frames.assign(ticket="枠連", c=0)]
        if (base.DATA / f"raw-0B42{'-最後' if period == '最後' else ''}.parquet").exists():
            seen.append(odds.live_quinella(base.GRADED, period, int(moment)).assign(ticket="馬連", c=0))
        seen = pd.concat([part[["race_id", "ticket", "a", "b", "c", "odds"]] for part in seen], ignore_index=True)
    joined = horses[["race_id", "horse_no", "win"]].merge(table, on=["race_id", "horse_no"], how="inner")
    return joined, seen.dropna(subset=["odds"])


def board(part: pd.DataFrame, seen: pd.DataFrame, params: dict[str, object], sold: dict[str, tuple[str, ...]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1年分の盤。"""
    keys = ["race_id", "ticket", "a", "b", "c"]
    mine = price.tables(part, "p", sold, tuple(params["powers"]), "p")
    market = price.tables(part, "m", sold, tuple(params["market_powers"]), "q")
    plain = price.tables(part, "m", sold, tuple(params["powers"]), "pm")
    table = mine.merge(market, on=keys).merge(plain, on=keys)
    table["guess"] = price.estimate(table, {ticket: np.array(value) for ticket, value in params["curve"].items()})
    table = table.merge(seen, on=keys, how="left").rename(columns={"odds": "seen"})
    table["price"] = table["seen"].fillna(table["guess"])
    return part, table


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    final = len(sys.argv) > 2 and sys.argv[2] == "最後"
    tag = "-最後" if final else ""
    table, sold = ability(tag), sold_map()
    parts, boards = [], []
    for period in ("最後",) if final else ("作る", "選ぶ"):
        rows, seen = rows_at(moment, period, table)
        for year in sorted(rows["race_date"].str[:4].unique()):
            some = rows[rows["race_date"].str[:4] == year]
            one, two = board(shift.apply(shift.model_of(int(year)), some, "win"), seen, params_for(int(year)), sold)
            parts.append(one.assign(period=period))
            boards.append(two)
    horses, table = pd.concat(parts, ignore_index=True), pd.concat(boards, ignore_index=True)
    horses.to_parquet(g.DATA / f"horses-{moment}{tag}.parquet", index=False)
    table.to_parquet(g.DATA / f"board-{moment}{tag}.parquet", index=False)
    print(f"{moment}: {horses['race_id'].nunique()} レース・{len(table):,} 組", horses.groupby(horses["race_date"].str[:4])["race_id"].nunique().to_dict())


if __name__ == "__main__":
    main()
