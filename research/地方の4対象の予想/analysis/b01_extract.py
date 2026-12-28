"""元DB の写しから、4対象の研究に要る表を取り出す（元DB そのものは開かない）。

    uv run python "research/地方の4対象の予想/analysis/b01_extract.py"            # 全部
    uv run python "research/地方の4対象の予想/analysis/b01_extract.py" races      # 1つだけ

取り出すもの（reports/地方の4対象の予想/data/）:
- races.parquet … 地方の全レース（ばんえいを含む。2016〜）と、4対象の区分（target）・買う時刻に分かる条件・出馬表の中央所属の馬の頭数（jra_horses）
- entries.parquet … 4対象のレースの出走馬（枠番・馬番・騎手・所属・異常区分・着順・確定の単勝）
- payouts.parquet … 4対象の9券種の払戻（同着は行が増える）。特払は a = 0 の行（買った全部に払う額）
- refunds.parquet … 返還の馬（kind=馬）・枠（kind=枠）・同じ枠どうし（kind=同枠）
- sold.parquet … レースと券種ごとの、発売の有無と確定の票数
- final-<券種>.parquet … 9券種の確定オッズ（買う時刻には分からない。参考と、オッズの読み替えの学習にだけ使う）
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import targets  # noqa: E402
from 共通 import keys  # noqa: E402

FROM_YEAR = "2016"
ODDS_FROM = "2019"
CONFIRMED = "00000000"          # 確定オッズの行の発表時刻
VENUES = """("競馬場コード" BETWEEN '30' AND '61' OR "競馬場コード" = '83')"""
WHERE = f"""{VENUES} AND "開催年" >= '{FROM_YEAR}'"""
SPACE = "\u3000"
#: 券種 → (払戻の表, 組番の1つの桁数)。
PAYOUT_TABLES = {"単勝": ("hr__単勝払戻", 2), "複勝": ("hr__複勝払戻", 2), "枠連": ("hr__枠連払戻", 1), "枠単": ("hr__枠単払戻", 1), "馬連": ("hr__馬連払戻", 2),
                 "馬単": ("hr__馬単払戻", 2), "ワイド": ("hr__ワイド払戻", 2), "3連複": ("hr__3連複払戻", 2), "3連単": ("hr__3連単払戻", 2)}
#: 券種 → (オッズの表, 使う列, 票数の合計の列, 見出しの表)。ワイドと複勝は最低オッズ。
ODDS_TABLES = {"単勝": ("o1__単勝オッズ", "オッズ", "単勝票数合計", "o1"), "複勝": ("o1__複勝オッズ", "最低オッズ", "複勝票数合計", "o1"), "枠連": ("o1__枠連オッズ", "オッズ", "枠連票数合計", "o1"),
               "枠単": ("oa__枠単オッズ", "オッズ", "枠単票数合計", "oa"), "馬連": ("o2__馬連オッズ", "オッズ", "馬連票数合計", "o2"), "馬単": ("o4__馬単オッズ", "オッズ", "馬単票数合計", "o4"),
               "ワイド": ("o3__ワイドオッズ", "最低オッズ", "ワイド票数合計", "o3"), "3連複": ("o5__3連複オッズ", "オッズ", "3連複票数合計", "o5"), "3連単": ("o6__3連単オッズ", "オッズ", "3連単票数合計", "o6")}
RACE_COLUMNS = {"競走名本題": "name", "競走名副題": "subtitle", "グレードコード": "grade", "競走種別コード": "age_code", "競走記号コード": "symbol", "重量種別コード": "weight_type",
                "競走条件名称": "condition", "トラックコード": "track", "天候コード": "weather", "芝馬場状態コード": "going_turf", "ダート馬場状態コード": "going_dirt", "発走時刻": "post_time", "データ区分": "stage"}


def number(column: str) -> str:
    return f"TRY_CAST({keys.q(column)} AS INTEGER)"


def column_of(con: duckdb.DuckDBPyConnection, table: str, part: str) -> str:
    """名前に ``part`` を含む列（空白の種類の違いを吸収する）。"""
    names = [row[0] for row in con.execute(f"SELECT column_name FROM duckdb_columns() WHERE table_name = '{table}'").fetchall()]
    return next(name for name in names if part in name.replace(SPACE, ""))


def races(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    texts = ", ".join(f"trim({keys.q(source)}) AS {name}" for source, name in RACE_COLUMNS.items())
    table = con.execute(f"""
        SELECT {keys.rid_expr()} AS race_id, {keys.race_date_expr()} AS date, "競馬場コード" AS venue, {number("レース番号")} AS race_no, {texts},
               {number("距離")} AS distance, {number("登録頭数")} AS entered, {number("出走頭数")} AS starters
        FROM ra WHERE {WHERE} {keys.latest_qualify(keys.RACE_KEY)}""").df()
    table["date"] = table["date"].astype(str).str[:10]
    table = table[~table["stage"].isin(["0"])].merge(jra_horses(con), on="race_id", how="left").sort_values("race_id").reset_index(drop=True)
    table["jra_horses"] = table["jra_horses"].fillna(0).astype(int)
    return table.assign(target=targets.classify(table))


def jra_horses(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """出馬表にいる中央所属の馬の頭数（取り消した馬も数える。格の無い中央地方交流の重賞を見分けるため）。"""
    return con.execute(f"""
        SELECT race_id, count(*) AS jra_horses FROM (
            SELECT {keys.rid_expr()} AS race_id, "東西所属コード" AS base_code FROM se WHERE {WHERE} {keys.latest_qualify((*keys.RACE_KEY, "馬番"))})
        WHERE base_code IN ('1', '2') GROUP BY 1""").df()


def entries(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    # ばんえいの負担重量（16進の3桁）などは、ここでは文字のまま残す
    return con.execute(f"""
        SELECT {keys.rid_expr()} AS race_id, {number("枠番")} AS frame, {number("馬番")} AS horse_no, "血統登録番号" AS horse_id, trim("馬名") AS horse_name, "東西所属コード" AS base_code,
               "性別コード" AS sex, {number("馬齢")} AS age, "騎手コード" AS jockey_code, trim("騎手名略称") AS jockey, "調教師コード" AS trainer_code, "負担重量" AS weight_raw, "馬体重" AS body_raw,
               trim("異常区分コード") AS abnormal, {number("確定着順")} AS finish, {number("単勝オッズ")} / 10.0 AS final_win, {number("単勝人気順")} AS final_rank, "データ区分" AS stage
        FROM se WHERE {WHERE} {keys.latest_qualify((*keys.RACE_KEY, "馬番"))}""").df()


def payouts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    parts = []
    for ticket, (table, width) in base_items(PAYOUT_TABLES):
        source = "組番" if base.SIZE[ticket] > 1 else "馬番"
        pick = [f'TRY_CAST(substr("{source}", {place * width + 1}, {width}) AS INTEGER)' if place < base.SIZE[ticket] else "0" for place in range(3)]
        part = con.execute(f"""
            SELECT race_id, coalesce(a, 0) AS a, coalesce(b, 0) AS b, coalesce(c, 0) AS c, max(payout) AS payout, min(rank) AS rank FROM (
                SELECT {keys.rid_expr()} AS race_id, {pick[0]} AS a, {pick[1]} AS b, {pick[2]} AS c, TRY_CAST("払戻金" AS BIGINT) AS payout, {number("人気順")} AS rank
                FROM {keys.q(table)} WHERE {WHERE})
            WHERE payout > 0 GROUP BY ALL""").df()
        parts.append(part.assign(ticket=ticket))
        print(f"払戻 {ticket}: {len(part):,} 組・{part['race_id'].nunique():,} レース・特払の行 {(part['a'] == 0).sum()}", flush=True)
    return pd.concat(parts, ignore_index=True)


def base_items(table: dict[str, tuple]) -> list[tuple[str, tuple]]:
    return [(ticket, table[ticket]) for ticket in base.TICKETS]


def refunds(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    parts = []
    for kind, part, count in (("馬", "返還馬番情報", 28), ("枠", "返還枠番情報", 8), ("同枠", "返還同枠情報", 8)):
        names = [row[0] for row in con.execute(f"SELECT column_name FROM duckdb_columns() WHERE table_name = 'hr' AND column_name LIKE '{part}%' ORDER BY column_index").fetchall()]
        assert len(names) == count, (kind, len(names))
        union = " UNION ALL ".join(f"SELECT {keys.rid_expr()} AS race_id, {place} AS number FROM hr WHERE {WHERE} AND {keys.q(name)} = '1'" for place, name in enumerate(names, 1))
        parts.append(con.execute(f"SELECT DISTINCT race_id, number FROM ({union})").df().assign(kind=kind))
    return pd.concat(parts, ignore_index=True)


def sold(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    parts = []
    for ticket, (_, _, total, head) in base_items(ODDS_TABLES):
        flag = column_of(con, head, f"発売フラグ{ticket}")
        parts.append(con.execute(f"""
            SELECT {keys.rid_expr()} AS race_id, max(CASE WHEN {keys.q(flag)} NOT IN ('0', '') THEN 1 ELSE 0 END) AS sold, max(TRY_CAST({keys.q(column_of(con, head, total))} AS BIGINT)) AS votes
            FROM {head} WHERE {WHERE} GROUP BY 1""").df().assign(ticket=ticket))
    return pd.concat(parts, ignore_index=True)


def last_announcement(head: str) -> str:
    """レースごとに、確定の断面の発表時刻（00000000）を選ぶ副問い合わせ。確定がまだ無いレースは、いちばん新しい断面にする。

    2026-10 からの元DB には、確定のほかに発売中の断面も入っている。混ぜて最小を取ると、確定より低い値になる。
    """
    return f"""SELECT {keys.rid_expr()} AS race_id, coalesce(max("発表月日時分") FILTER ("発表月日時分" = '{CONFIRMED}'), max("発表月日時分")) AS announced
               FROM {head} WHERE {VENUES} AND "開催年" >= '{ODDS_FROM}' GROUP BY 1"""


def final_odds(con: duckdb.DuckDBPyConnection, chosen: pd.DataFrame, tickets: tuple[str, ...] = base.TICKETS) -> None:
    con.register("chosen", chosen[["race_id"]])
    for ticket, (table, column, _, head) in base_items(ODDS_TABLES):
        if ticket not in tickets:
            continue
        width = PAYOUT_TABLES[ticket][1]
        source = "組番" if base.SIZE[ticket] > 1 else "馬番"
        pick = [f'CAST(TRY_CAST(substr("{source}", {place * width + 1}, {width}) AS INTEGER) AS TINYINT)' if place < base.SIZE[ticket] else "CAST(0 AS TINYINT)" for place in range(3)]
        path = base.DATA / f"final-{ticket}.parquet"
        con.execute(f"""COPY (
            SELECT race_id, a, b, c, min(odds) AS odds FROM (
                SELECT {keys.rid_expr()} AS race_id, {pick[0]} AS a, {pick[1]} AS b, {pick[2]} AS c, TRY_CAST({keys.q(column)} AS DOUBLE) / 10.0 AS odds, "発表月日時分" AS announced
                FROM {keys.q(table)} WHERE {VENUES} AND "開催年" >= '{ODDS_FROM}')
            JOIN ({last_announcement(head)}) USING (race_id, announced) WHERE odds > 0 AND a > 0 AND race_id IN (SELECT race_id FROM chosen) GROUP BY ALL
            ) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        print(f"確定オッズ {ticket}: {con.execute(f'''SELECT count(*), count(DISTINCT race_id) FROM '{path.as_posix()}' ''').fetchone()}", flush=True)


def main() -> None:
    common.lower_priority()
    only = sys.argv[1:]
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    con.execute("SET threads = 6")
    base.DATA.mkdir(parents=True, exist_ok=True)
    if not only or "races" in only:
        races(con).to_parquet(base.DATA / "races.parquet", index=False)
    chosen = pd.read_parquet(base.DATA / "races.parquet")
    chosen = chosen[chosen["target"] != base.OTHER]
    print(chosen.groupby("target").size().to_string(), flush=True)
    for name, build in (("entries", entries), ("payouts", payouts), ("refunds", refunds), ("sold", sold)):
        if only and name not in only:
            continue
        table = build(con)
        table = table[table["race_id"].isin(set(chosen["race_id"]))].reset_index(drop=True)
        table.to_parquet(base.DATA / f"{name}.parquet", index=False)
        print(f"{name}: {len(table):,} 行・{table['race_id'].nunique():,} レース", flush=True)
    if not only or "odds" in only:
        final_odds(con, chosen)


if __name__ == "__main__":
    main()
