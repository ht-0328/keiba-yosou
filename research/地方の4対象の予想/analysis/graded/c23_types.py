"""着順の型（中央・地方の並び）と、売れ方の偏りを数える。

    python c23_types.py 14

- 見込み = 買う時刻の単勝の売れ方から出した、その並びになる確率の合計。実際との差を、標準誤差で割って比べる。
- 種類ごとの戻り = その種類の組を全部、オッズの逆数に比例した金額で買ったときの回収率（どの組が当たっても払戻が同じになる買い方。1点の大当たりに振り回されにくい）。
決めごとは docs/交流重賞の重点改善-先に決めたこと.md の 1・2。出力は graded/21-着順の型.md・22-売れ方の偏り.md と data/types-<時刻>.parquet。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import g_common as g
from c22_boards import PERIODS, Seen
from g_common import common

ORDERS = ("中中中", "中中地", "中地中", "中地地", "地中中", "地中地", "地地中", "地地地")
LINE = 2.0
VENUE = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀"}
RANKS = [(1, 1, "1"), (2, 3, "2〜3"), (4, 5, "4〜5"), (6, 8, "6〜8"), (9, 99, "9〜")]


def sides(seen: Seen) -> pd.Series:
    """（race_id, 馬番）→ 中・地。"""
    return seen.horses.set_index(["race_id", "horse_no"])["is_jra"].map({True: "中", False: "地"})


def side_of(table: pd.DataFrame, column: str, side: pd.Series) -> np.ndarray:
    return side.reindex(pd.MultiIndex.from_frame(table[["race_id", column]])).to_numpy()


def race_types(seen: Seen) -> pd.DataFrame:
    """レースごとの、8 通りの並びの見込みと実際（同着は分ける）。"""
    trio = seen.board[seen.board["ticket"] == "3連単"][["race_id", "a", "b", "c", "p", "payout"]].copy()
    side = sides(seen)
    trio["kind"] = side_of(trio, "a", side) + side_of(trio, "b", side) + side_of(trio, "c", side)
    hoped = trio.groupby(["race_id", "kind"])["p"].sum().unstack().reindex(columns=ORDERS).fillna(0.0)
    hit = trio[trio["payout"] > 0]
    real = (1 / hit.groupby("race_id")["payout"].transform("size")).groupby([hit["race_id"], hit["kind"]]).sum().unstack().reindex(columns=ORDERS, index=hoped.index).fillna(0.0)
    table = pd.concat({"見込み": hoped, "実際": real}, axis=1)
    table.columns = [f"{kind}_{name}" for kind, name in table.columns]
    return seen.races[seen.races["usable"]].merge(table, left_on="race_id", right_index=True)


def add_events(table: pd.DataFrame) -> pd.DataFrame:
    """地方の馬が 1着・2着・3着・2着か3着 に入る、見込みと実際。"""
    out = table.copy()
    for kind in ("見込み", "実際"):
        for name, wanted in EVENTS.items():
            out[f"{kind}_{name}"] = out[[f"{kind}_{order}" for order in ORDERS if wanted(order)]].sum(axis=1)
    return out


EVENTS = {"地方が1着": lambda order: order[0] == "地", "地方が2着": lambda order: order[1] == "地", "地方が3着": lambda order: order[2] == "地", "地方が2着か3着": lambda order: "地" in order[1:], "3頭とも中央": lambda order: order == "中中中"}


def compare(part: pd.DataFrame, name: str) -> tuple[int, float, float, float]:
    """レース数・実際の割合・見込みの割合・差を標準誤差で割った値。"""
    if not len(part):
        return 0, np.nan, np.nan, np.nan
    hoped, real = part[f"見込み_{name}"], part[f"実際_{name}"]
    spread = float(np.sqrt((hoped * (1 - hoped)).sum()))
    return len(part), float(real.mean()), float(hoped.mean()), float((real - hoped).sum() / spread) if spread else np.nan


def shown(found: tuple[int, float, float, float]) -> str:
    count, real, hoped, z = found
    return "－" if not count else f"{common.pct(real, 0)}／{common.pct(hoped, 0)}（{z:+.1f}・{count}）"


def cuts(table: pd.DataFrame) -> dict[str, pd.Series]:
    """分ける条件（文書の 1 のとおり）。"""
    return {
        "全部": pd.Series("全部", index=table.index), "競馬場": table["venue"].map(VENUE), "競馬場の大きさ": table["small"].map({True: "小回り", False: "大きい"}),
        "距離": pd.cut(table["distance"], [0, 1400, 1800, 2000, 9999], labels=["1400以下", "1401〜1800", "1801〜2000", "2001以上"]).astype(str), "格": table["grade"].map({"A": "JpnI・GI", "B": "JpnII", "C": "JpnIII"}),
        "頭数": pd.cut(table["field"], [0, 9, 11, 99], labels=["9以下", "10〜11", "12以上"]).astype(str), "中央の馬の頭数": pd.cut(table["jra"], [0, 4, 5, 99], labels=["4以下", "5", "6以上"]).astype(str),
        "地方の1番手の人気": pd.cut(table["best_local"].fillna(99), [0, 3, 5, 99], labels=["3番人気以内", "4〜5番人気", "6番人気以下"]).astype(str), "年齢": table["young"].map({True: "2・3歳", False: "古馬"}), "牝馬限定": table["mare"].map({True: "牝馬限定", False: "それ以外"})}


def condition_rows(table: pd.DataFrame, name: str) -> tuple[list[list[object]], int, int, int]:
    """1つの出来事の、条件ごとの行。（行, 数えた区切り, 型があると言える数, そのうち続いている数）。"""
    rows, counted, found, kept = [], 0, 0, 0
    for title, key in cuts(table).items():
        for value in sorted(key.unique(), key=str):
            part = table[key == value]
            by = {period: compare(part[part["period"] == period], name) for period in PERIODS}
            early = compare(part[part["period"].isin(["前", "作る"])], name)
            same = by["前"][0] > 0 and by["作る"][0] > 0 and np.sign(by["前"][3]) == np.sign(by["作る"][3])
            typed = bool(same and abs(early[3]) >= LINE)
            going = typed and all(np.sign(by[period][3]) == np.sign(early[3]) for period in ("選ぶ", "最後") if by[period][0])
            counted, found, kept = counted + 1, found + typed, kept + going
            rows.append([title, value, *[shown(by[period]) for period in PERIODS], f"{early[3]:+.1f}", "型がある・続いている" if going else "型がある・続かない" if typed else ""])
    return rows, counted, found, kept


def type_page(table: pd.DataFrame, moment: str) -> list[str]:
    lines = ["# 着順の型（中央と地方の並び）", "", f"- 発走 {moment} 分前の単勝の売れ方から出した見込みと、実際を比べた。「前」（2016〜2019 年）だけは確定の単勝。もとの対象（競走格 A・B・C）だけ。",
             "- 欄の読み方: 実際／見込み（差を標準誤差で割った値・レース数）。±2 を超えると、偶然だけでは出にくい差。", "", "## 1・2・3着の並び", ""]
    names = [f"{order[0]}→{order[1]}→{order[2]}" for order in ORDERS]
    lines += [common.table(["並び", *PERIODS, "前＋作る"], [[name, *[shown(compare(table[table["period"] == period], order)) for period in PERIODS], f"{compare(table[table['period'].isin(['前', '作る'])], order)[3]:+.1f}"] for name, order in zip(names, ORDERS)]), ""]
    total = {"数えた": 0, "型": 0, "続く": 0}
    for name in ("地方が2着か3着", "地方が2着", "地方が3着", "地方が1着"):
        rows, counted, found, kept = condition_rows(table, name)
        total = {"数えた": total["数えた"] + counted, "型": total["型"] + found, "続く": total["続く"] + kept}
        lines += [f"## {name}", "", common.table(["分け方", "区切り", *PERIODS, "前＋作るの差（標準誤差の何倍）", "判定"], rows), ""]
    chance = total["数えた"] * 0.0455 * 0.5 * 2          # 前と作るの向きがそろい、合わせて2倍を超える割合のおおよその上限
    return lines + [f"- 数えた区切りは {total['数えた']}。「型がある」は {total['型']}（偶然だけでも {chance:.0f} 前後までは出る）、そのうち選ぶ・最後でも同じ向きは {total['続く']}。", ""]


def rate(part: pd.DataFrame) -> str:
    """100 円ずつの回収率と、実際の当たり ÷ 見込みの当たり。"""
    if not len(part):
        return "－"
    return f"{common.pct(part['paid'].sum() / part['stake'].sum(), 0)}（{(part['paid'] > 0).sum() / part['p'].sum():.2f}・{len(part)}）"


def bias_rows(seen: Seen, ticket: str) -> list[list[object]]:
    rows = []
    table = seen.board[(seen.board["ticket"] == ticket) & (seen.board["stake"] > 0)].merge(seen.horses[["race_id", "horse_no", "is_jra", "pop", "side_rank"]], left_on=["race_id", "a"], right_on=["race_id", "horse_no"])
    for side, name in ((True, "中央"), (False, "地方")):
        for low, high, text in RANKS:
            part = table[(table["is_jra"] == side) & table["pop"].between(low, high)]
            rows.append([name, f"{text}番人気", *[rate(part[part["period"] == period]) for period in PERIODS]])
        for order in (1, 2, 3, 4):
            part = table[(table["is_jra"] == side) & (table["side_rank"] == order)]
            rows.append([name, f"{name}の中で {order} 番手", *[rate(part[part["period"] == period]) for period in PERIODS]])
    return rows


def kinds(seen: Seen) -> pd.DataFrame:
    """馬番の組の券種に、並びの種類を付ける。"""
    side, parts = sides(seen), []
    for ticket in ("馬連", "ワイド", "馬単", "3連複", "3連単"):
        table = seen.board[(seen.board["ticket"] == ticket) & (seen.board["stake"] > 0)].copy()
        columns = ("a", "b", "c") if ticket.startswith("3") else ("a", "b")
        text = sum((pd.Series(side_of(table, column, side), index=table.index) for column in columns[1:]), pd.Series(side_of(table, "a", side), index=table.index))
        table["kind"] = text if ticket in ("馬単", "3連単") else ["中" * word.count("中") + "地" * word.count("地") for word in text]
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def even_return(part: pd.DataFrame, price: str) -> tuple[float, float, float, int]:
    """その種類を全部、``price`` の逆数に比例した金額で買ったときの、回収率と 95% の幅と、当たったレース。"""
    part = part[part[price] > 0]
    share = 1 / part[price]
    back = share * part["payout"] / 100
    race = pd.DataFrame({"cost": share.groupby(part["race_id"]).sum(), "back": back.groupby(part["race_id"]).sum()})
    if not len(race):
        return np.nan, np.nan, np.nan, 0
    low, high = g.boot_rate(race["back"].to_numpy(), race["cost"].to_numpy(), 2000)
    return race["back"].sum() / race["cost"].sum(), low, high, int((race["back"] > 0).sum())


def kind_rows(table: pd.DataFrame, price: str, periods: tuple[str, ...]) -> list[list[object]]:
    rows = []
    for (ticket, kind), part in table.groupby(["ticket", "kind"], sort=False):
        cells = []
        for period in periods:
            value, low, high, hits = even_return(part[part["period"] == period], price)
            cells.append("－" if value != value else f"{value * 100:.0f}%（{low * 100:.0f}〜{high * 100:.0f}・{hits}）")
        rows.append([ticket, "→".join(kind) if ticket in ("馬単", "3連単") else "・".join(kind), *cells])
    return sorted(rows, key=lambda row: (("馬連", "ワイド", "馬単", "3連複", "3連単").index(row[0]), row[1]))


def bias_page(seen: Seen, moment: str) -> list[str]:
    lines = ["# 売れ方の偏り", "", f"- 発走 {moment} 分前の人気で分け、実際の払戻で精算した（「前」だけは確定の人気）。欄は 回収率（実際の当たり ÷ 見込みの当たり・頭数）。1.00 より下は、見込みより来ていない = 売れすぎ。", ""]
    for ticket in ("単勝", "複勝"):
        lines += [f"## {ticket}", "", common.table(["馬", "人気", *PERIODS], bias_rows(seen, ticket)), ""]
    table = kinds(seen)
    lines += ["## 組の種類ごとの戻り（買う時刻に分かる値で金額を決める）", "", "- その種類の組を全部、買う時刻のオッズ（見えない券種は見積もり）の逆数に比例した金額で買ったとき。欄は 回収率（95%の幅・当たったレース）。", "",
              common.table(["券種", "並び", *PERIODS], kind_rows(table, "price", PERIODS)), "", "## 組の種類ごとの戻り（確定オッズで金額を決める・参考）", "", "- 確定オッズは買う時刻には見えない。値段の付き方の偏りだけを見る。「前」は 2019 年の分だけ。", "",
              common.table(["券種", "並び", *PERIODS], kind_rows(table, "final", PERIODS)), ""]
    return lines


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen = Seen.read(moment)
    table = add_events(race_types(seen))
    table.to_parquet(g.DATA / f"types-{moment}.parquet", index=False)
    one, two = type_page(table, moment), bias_page(seen, moment)
    g.write(g.OUT / "21-着順の型.md", one)
    g.write(g.OUT / "22-売れ方の偏り.md", two)
    print("\n".join(one + two))


if __name__ == "__main__":
    main()
