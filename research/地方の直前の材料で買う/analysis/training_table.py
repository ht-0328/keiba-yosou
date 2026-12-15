"""道具「地方の直前の買い目」の学習用の表を作る。

    uv run python "research/地方の直前の材料で買う/analysis/training_table.py"            # 締め切りの 12分前の断面で作る
    uv run python "research/地方の直前の材料で買う/analysis/training_table.py" --minutes 10

材料は reports/地方の12分前の材料で買う/ にあるもの:
- chunks/: 時系列オッズの断面（odds_history_fetch.py が貯めたもの）。「今の断面」は、締め切りの --minutes 分前かそれより前でいちばん新しい発売中の断面。
  前の断面（約2分前・約5分前・約10分前・約20分前・約35分前）は、通知のとき（tools/地方の直前の買い目/repository の OddsSnapshotRepository）と同じに、
  今の断面の時刻から数えて、その時刻かそれより前でいちばん新しい断面を取る
- table.pkl: 馬ごとの確定オッズ・着順・オッズを使わない出馬表の時点の予想（odds_table.py が作る）
- pred-stale12/: 12分前のオッズを材料にした当日の時点の予想（stale_odds_swap.py で作業用の DB の写しのオッズを差し替えて backtest したもの）
- 先生（確定オッズを材料にした当日の時点の予想）は reports/地方競馬の近走と適性から3着以内を予想/predictions-2024検証/

表の行は、通知が買い目を決めるときに見えていたものにそろえる（README の「分かったこと」の 12・13・15）:
- --minutes は、当日の予想に渡したオッズの時刻（pred-stale12 の 12分前）と同じにする。通知では、予想に渡すオッズと今の断面は同じ時刻のものである。
- 着順の無い馬（競走中止など）は、負けた馬（1着でも 3着以内でもない馬）として残す。落とすと、残りの馬のオッズの合計から「このレースは走り切らない馬がいる」と読めてしまう。
- 今の断面にオッズのあった馬が表にそろわないレース（断面のあとに取消・除外になった馬がいる、予想の無い馬がいる）は、レースごと外す。
- 同じ分に断面が2つあるときは、あとに届いたほうを使う（通知の時系列オッズの DB に残るのも、あとの断面である）。
1着の馬がちょうど1頭のレースだけを残す。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

_PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(_PROJECT / "tools")]

from 地方の直前の買い目 import late_columns as c  # noqa: E402
from 地方の直前の買い目.late_training_table import DEFAULT_PATH  # noqa: E402
from 地方の直前の買い目.repository.odds_snapshot_repository import EARLIER, EARLIER_A  # noqa: E402

SOURCE = _PROJECT / "reports" / "地方の12分前の材料で買う"
TEACHER = _PROJECT / "reports" / "地方競馬の近走と適性から3着以内を予想" / "predictions-2024検証"
#: 当日の予想（pred-stale12）に渡したオッズが、締め切りの何分前の断面か。今の断面も同じ時刻にそろえる。
STALE_MINUTES = 12
#: 断面のファイルの列（CSV には見出しが無い）。
_CSV_COLUMNS = "{'key':'VARCHAR','kubun':'VARCHAR','announced':'VARCHAR','win_total':'BIGINT','horse_no':'INTEGER','win':'DOUBLE','plo':'DOUBLE','phi':'DOUBLE'}"
#: 発表月日時分（MMDDhhmm）→ その月の中での分。
_MINUTE = "(CAST(substr(announced,3,2) AS INT)*24 + CAST(substr(announced,5,2) AS INT))*60 + CAST(substr(announced,7,2) AS INT)"
#: 断面の新しさの順（分 → 届いた順 ``seq``）。発表月日時分は分までなので、同じ分に断面が2つあるときは、あとに届いたほうを新しいと見る。
#: 通知の時系列オッズの DB も、同じ発表時刻の断面はあとに届いたもので上書きされる。届いた順で決めるので、作るたびに同じ表になる。
_ORDER = f"CAST({_MINUTE} AS BIGINT) * 100000000000 + seq"


def snapshots(minutes: int) -> pd.DataFrame:
    """馬ごとの、今の断面と前の断面のオッズ（鍵は ``key``（開催日・競馬場・レース番号の 12桁）と馬番）。今の断面にオッズの無い馬は入らない。"""
    folder = (SOURCE / "chunks").as_posix()
    mem = duckdb.connect()
    mem.execute("SET preserve_insertion_order = true")   # 分割ファイルの中の並び（届いた順）を ``seq`` に写すため
    mem.execute(f"""CREATE TABLE t AS SELECT key, kubun, horse_no, win, plo, phi, {_MINUTE} AS m, {_ORDER} AS o FROM (
        SELECT *, row_number() OVER () AS seq FROM (
            SELECT * FROM read_parquet('{folder}/snaps-*.parquet') UNION ALL
            SELECT * FROM read_csv('{folder}/snaps-*.csv', header=false, columns={_CSV_COLUMNS}))) WHERE win > 0""")
    mem.execute(f"""CREATE TABLE now AS SELECT key, max(m) FILTER (WHERE kubun = '1' AND m <= close_m - {minutes}) AS now_m FROM (
        SELECT *, coalesce(min(m) FILTER (WHERE kubun = '3') OVER (PARTITION BY key), max(m) FILTER (WHERE kubun = '1') OVER (PARTITION BY key)) AS close_m
        FROM t) GROUP BY key""")
    earlier = ", ".join(f"arg_max(t.win, t.o) FILTER (WHERE t.m <= n.now_m - {back}) AS {name}" for name, back in EARLIER.items())
    return mem.execute(f"""
        WITH win_wide AS (
            SELECT t.key, t.horse_no, arg_max(t.win, t.o) AS {c.ODDS_NOW}, {earlier}, arg_min(t.win, t.o) AS {c.ODDS_FIRST}, max(t.m) AS last_m, max(n.now_m) AS now_m
            FROM t JOIN now n USING (key) WHERE t.kubun = '1' AND t.m <= n.now_m GROUP BY t.key, t.horse_no
        ), place_wide AS (
            SELECT t.key, t.horse_no, arg_max(t.plo, t.o) FILTER (WHERE t.m = n.now_m) AS {c.PLACE_LOW}, arg_max(t.phi, t.o) FILTER (WHERE t.m = n.now_m) AS {c.PLACE_HIGH},
                   arg_max(t.plo, t.o) FILTER (WHERE t.m <= n.now_m - {EARLIER_A}) AS {c.PLACE_LOW_A}
            FROM t JOIN now n USING (key) WHERE t.plo > 0 AND t.m <= n.now_m GROUP BY t.key, t.horse_no
        )
        SELECT w.* EXCLUDE (last_m, now_m), p.{c.PLACE_LOW}, p.{c.PLACE_HIGH}, p.{c.PLACE_LOW_A}
        FROM win_wide w LEFT JOIN place_wide p USING (key, horse_no) WHERE w.last_m = w.now_m""").df()


def same_field(table: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """今の断面にオッズのあった馬（``now``）が、全部 ``table`` にそろっているレースの行だけを返す。

    1頭でも欠けると、残りの馬のオッズの逆数の合計（特徴量 ``over``）が小さくなり、通知のときには分からない
    「買えたのに走らなかった馬・走り切らなかった馬がいる」がモデルに読めてしまう。"""
    in_snapshot = now.groupby("key").size()
    in_table = table.groupby("key").size()
    complete = in_table.index[in_table == in_snapshot.reindex(in_table.index)]
    return table[table["key"].isin(complete)]


def probabilities(path: Path, name: str) -> pd.DataFrame:
    """backtest の予測の表（レースID・馬番・確率）を、結ぶ鍵と ``name`` の列にする。"""
    table = pd.read_pickle(path)
    frame = pd.DataFrame({c.RACE_ID: table["レースID"].astype(str), c.HORSE_NO: pd.to_numeric(table["馬番"], errors="coerce"),
                          name: table["確率"].astype(float)})
    return frame.dropna().astype({c.HORSE_NO: int}).drop_duplicates([c.RACE_ID, c.HORSE_NO])


def main(args: argparse.Namespace) -> None:
    results = pd.read_pickle(SOURCE / "table.pkl").rename(columns={"p1_thu": c.WIN_FREE, "p3_thu": c.TOP3_FREE, "win_odds": c.FINAL_ODDS})
    results = results[["key", c.RACE_ID, c.HORSE_NO, c.RACE_DATE, c.FIELD_SIZE, c.WIN_FREE, c.TOP3_FREE, c.FINAL_ODDS, "finish", c.WON]]
    now = snapshots(args.minutes)
    table = results.merge(now, on=["key", c.HORSE_NO], how="inner")
    for path, name in ((SOURCE / "pred-stale12" / "race_day-1着.pkl", c.WIN_MODEL), (SOURCE / "pred-stale12" / "race_day.pkl", c.TOP3_MODEL),
                       (TEACHER / "race_day-1着.pkl", c.WIN_TEACHER)):
        table = table.merge(probabilities(path, name), on=[c.RACE_ID, c.HORSE_NO], how="left")
    table = table.dropna(subset=[c.ODDS_NOW, c.FINAL_ODDS, c.WIN_MODEL])
    table = table[(table[c.FINAL_ODDS] > 0) & (table[c.ODDS_NOW] > 0)]
    table = table[table.groupby(c.RACE_ID)[c.WON].transform("sum") == 1]
    table = same_field(table, now)
    table = table.assign(**{c.PLACED: table["finish"].between(1, 3).astype(int)})
    out = table[[*c.MATERIAL_COLUMNS, c.FINAL_ODDS, c.WON, c.PLACED, c.WIN_TEACHER]].reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(args.out)
    print(f"書きました: {args.out}（{out[c.RACE_ID].nunique():,} レース・{len(out):,} 頭・{out[c.RACE_DATE].min()}〜{out[c.RACE_DATE].max()}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--minutes", type=int, default=STALE_MINUTES,
                        help=f"締め切りの何分前の断面で作るか（既定: {STALE_MINUTES}。当日の予想に渡したオッズの時刻と同じ）")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH, help=f"書く先（既定: {DEFAULT_PATH}）")
    main(parser.parse_args())
