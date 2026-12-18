"""元DB を、ある時刻（基準時刻）に見えていた形で読めるようにする（中央の元DB）。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import duckdb

from . import keys

#: 時刻の決め方の説明。元DB の行には「受け取った時刻」が無いので、JRA-VAN の発表時刻（発表月日時分）で代える。
BASIS = "発表時刻による近似（元DB に受け取った時刻が無いので、発表月日時分で絞る）"
#: 基準時刻と、まだ走っていないレースを入れておく一時表の名前。
_SETTING, _AHEAD = "as_of_setting", "as_of_ahead_races"
_ANNOUNCED = "発表月日時分"
#: 出走の行（se）の、レース前の版のデータ区分（1 出走馬名表・2 出馬表）。これ以外（速報成績・成績）は結果が入っている。
_ENTRY_STAGES: tuple[str, ...] = ("1", "2")
#: 結果の入った行をレース前の形に伏せるときに入れるデータ区分（出馬表）。
_MASKED_STAGE = "2"
#: 枠順の出る前の行（出走馬名表）の馬番と枠番。元DB は、枠順が出たあとも出走馬名表の行（馬番が未定）を残している。
_NO_NUMBER, _NO_FRAME = "00", "0"
#: 枠順（出馬表）が見えるようになる時刻: 開催日の前日のこの時刻から。元DB に出馬表の発表時刻が無いので、決めた時刻で代える。
_DRAW_HOURS_BEFORE_RACE_DAY = 12
#: 締め切り前のオッズの断面のデータ区分（1 中間・2 前日売最終・3 最終）。4・5（確定）と 9（中止）は、まだ走っていないレースでは見せない。
_OPEN_ODDS_STAGES: tuple[str, ...] = keys.ODDS_BEFORE_FINAL_STAGES
#: オッズの親と子の表。
_ODDS_HEADERS: tuple[str, ...] = ("o1", "o2", "o3", "o4", "o5", "o6")
_ODDS_CHILDREN: tuple[str, ...] = ("o1__単勝オッズ", "o1__複勝オッズ", "o1__枠連オッズ", "o2__馬連オッズ", "o3__ワイドオッズ", "o4__馬単オッズ",
                                   "o5__3連複オッズ", "o6__3連単オッズ")
#: 発表のたびに行が足される速報（天候馬場状態・出走取消・騎手変更・発走時刻変更・コース変更）。発表月日時分で絞る。
_REPORTS: tuple[str, ...] = ("we", "av", "jc", "tc", "cc")
#: 発表時刻の入っていない行（``00000000``）。天候馬場状態の、その日の初めの状態（変更識別 1）の行がこの形で、その開催日の朝から見えるものとして扱う。
_NO_TIME = "00000000"
#: 馬体重の速報（親と子）。実DB の親の行は発表時刻が入っていない（``00000000``）ので、そのときは、発走のこの分数前から見えるものとして扱う
#: （馬体重の発表は発走のおよそ 70 分前。見えない側に少し倒す）。発表時刻の入った行があれば、その時刻で決める。子は、親が見えるレースだけ見せる。
_WEIGHT_TABLES: tuple[str, ...] = ("wh", "wh__馬体重情報")
_WEIGHT_MINUTES_BEFORE_POST = 60
#: レースのあとにだけ入る表（払戻・票数・コーナー通過順位・1着馬の相手馬）。まだ走っていないレースの行は見せない。
_RESULT_TABLES: tuple[str, ...] = (
    "hr", "hr__単勝払戻", "hr__複勝払戻", "hr__枠連払戻", "hr__馬連払戻", "hr__ワイド払戻", "hr__馬単払戻", "hr__3連複払戻", "hr__3連単払戻",
    "hr__予備", "h1", "h1__単勝票数", "h1__複勝票数", "h1__枠連票数", "h1__馬連票数", "h1__ワイド票数", "h1__馬単票数", "h1__3連複票数",
    "h6", "h6__3連単票数", "ra__コーナー通過順位", "se__1着馬_相手馬_情報",
)
#: 出走の行（se）の、レースのあとに決まる列。空にする列と、同じ桁数の 0 にする列（実DB の出馬表の行と同じ形）。
_ENTRY_BLANKS: tuple[str, ...] = ("着差コード", "＋着差コード", "＋＋着差コード")
#: 出走の行（se）の馬体重の列。馬体重が見える時刻になるまでは空にする（実DB は、当日の発表のあと、出走の行にも馬体重が入る）。
_ENTRY_WEIGHTS: tuple[str, ...] = ("馬体重", "増減符号", "増減差")
_ENTRY_ZEROS: tuple[str, ...] = (
    "異常区分コード", "入線順位", "確定着順", "同着区分", "同着頭数", "走破タイム", "1コーナーでの順位", "2コーナーでの順位", "3コーナーでの順位",
    "4コーナーでの順位", "単勝オッズ", "単勝人気順", "獲得本賞金", "獲得付加賞金", "後4ハロンタイム", "後3ハロンタイム", "タイム差",
    "レコード更新区分", "今回レース脚質判定",
)
#: レースの行（ra）の、レースのあとに決まる列（同じ桁数の 0 にする）。
_RACE_ZEROS: tuple[str, ...] = (
    "入線頭数", *(f"ラップタイム_{index:02d}" for index in range(1, 26)),
    "障害マイルタイム", "前3ハロン", "前4ハロン", "後3ハロン", "後4ハロン", "レコード更新区分",
)
#: レースの行（ra）の天候と馬場状態の列 → 天候馬場状態の速報（we）の列。まだ走っていないレースは、その時刻に見えていた速報の値にする
#: （実DB は、当日の発表のあと、レースの行にも天候と馬場状態が入る）。
_RACE_GOING: dict[str, str] = {"天候コード": "天候状態", "芝馬場状態コード": "馬場状態・芝", "ダート馬場状態コード": "馬場状態・ダート"}
_GOING_TABLE = "we"
#: 開催日・競馬場の鍵（天候馬場状態の速報の単位。レース番号を持たない）。
_MEETING_KEY: tuple[str, ...] = keys.RACE_KEY[:-1]
#: まだ発表されていない天候・馬場状態の値。
_NO_GOING = "0"
#: 発走時刻の無いレースの発走時刻の扱い（その日の終わり。まだ走っていない側に倒す）。
_UNKNOWN_POST = "2359"


class AsOfView:
    """過去のレースを予想し直すと、元DB には発走のあとに届いた値（確定オッズ・着順・馬体重・あとの断面のオッズ）が入っている。
    ``install`` は、接続に一時ビューを作って、元の表と同じ名前で「基準時刻 ``as_of`` に見えていた行と値」だけを読めるようにする。
    どの読み込み（リポジトリ・事実表）も表を名前で読むので、1か所で全部の入力に効く。元DB そのものは書き換えない（一時ビューは接続を閉じると消える）。

    まだ走っていないレース = 発走時刻が ``as_of`` より後のレース。見え方は次のとおり。
    - オッズ（``o1``〜``o6`` と子）: まだ走っていないレースは、締め切り前の断面（データ区分 1〜3）で、発表時刻が ``as_of`` 以前の行だけ。
      確定の断面と、あとの断面は見えない。走り終わったレースは全部見える。
    - 速報（天候馬場状態・出走取消・騎手変更・発走時刻変更・コース変更）: ``as_of`` の日より前の行と、発表時刻が ``as_of`` 以前の行。
      天候馬場状態のその日の初めの状態の行（発表時刻が入っていない）は、その開催日の朝から見える。
    - 馬体重: まだ走っていないレースは、発表時刻が ``as_of`` 以前のレースだけ。発表時刻の入っていない行（実DB はこの形）は、発走の 60 分前から見える。
    - 出走の行（``se``）: まだ走っていないレースは、レース前の形の行だけ。枠順が見える時刻（開催日の前日の 12:00 から）なら馬番のある行、
      その前なら出走馬名表の行（馬番が未定）。元DB に残っているのが結果の入った行だけなら、あとで決まる列（着順・タイム・単勝オッズ・人気・
      異常区分など）を出馬表と同じ空の値にして見せる（枠順の見えない時刻は、馬番と枠番も未定にする）。馬体重の列は、馬体重が見える時刻までは空。
    - レースの行（``ra``）: まだ走っていないレースは、あとで決まる列（ラップ・上がり）を空の値にし、天候と馬場状態は、その時刻に見えていた
      天候馬場状態の速報の値にする（まだ無ければ未発表）。速報が DB に1つも無い開催日（古いレース）は、その開催日の当日だけ、レースの行の値で代える。
    - 払戻・票数・コーナー通過順位: まだ走っていないレースの行は見えない。
    元DB の行には受け取った時刻が無いので、発表時刻で絞る（``BASIS``）。馬・騎手などのマスタは、いまの値のまま（対象外）。

    ``current`` は、その接続に入れてある基準時刻（入れていなければ None）。``summary`` は、基準時刻・時刻の決め方・まだ走っていないレースの数・
    レース前の版が無く列を伏せたレースの数（記録に残すための件数）。

    例: 15:40 発走のレースを ``as_of`` 15:30 で読むと、15:28 発表の単勝オッズは見え、15:35 発表の断面と確定オッズは見えない。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, as_of: datetime) -> None:
        self._con = con
        self._as_of = as_of
        self._stamp = f"{as_of:%Y%m%d%H%M}"

    def install(self) -> AsOfView:
        """一時ビューを作る。もう入っていれば作り直す。レースの表（``ra``）の無い DB では ``LookupError``。"""
        self.remove()
        self._catalog = self._con.execute("SELECT current_database()").fetchone()[0]
        if not self._columns("ra"):
            raise LookupError("レースの表（ra）がありません")
        self._con.execute(f"CREATE TEMP TABLE {_SETTING} AS SELECT '{self._as_of.isoformat(timespec='minutes')}' AS as_of")
        self._con.execute(f"CREATE TEMP TABLE {_AHEAD} AS {self._ahead_sql()}")
        for table, sql in self._views().items():
            self._con.execute(f"CREATE TEMP VIEW {keys.q(table)} AS {sql}")
        return self

    def remove(self) -> None:
        """入れてある一時ビューと一時表を消す（入っていなければ何もしない）。"""
        views = self._con.execute("SELECT view_name FROM duckdb_views() WHERE temporary AND NOT internal").fetchall()
        known = {*_ODDS_HEADERS, *_ODDS_CHILDREN, *_REPORTS, *_WEIGHT_TABLES, *_RESULT_TABLES, "se", "ra"}
        for (name,) in views:
            if name in known:
                self._con.execute(f"DROP VIEW temp.main.{keys.q(name)}")
        for table in (_SETTING, _AHEAD):
            self._con.execute(f"DROP TABLE IF EXISTS temp.main.{table}")

    @staticmethod
    def current(con: duckdb.DuckDBPyConnection) -> datetime | None:
        found = con.execute("SELECT count(*) FROM duckdb_tables() WHERE temporary AND table_name = ?", [_SETTING]).fetchone()[0]
        return datetime.fromisoformat(con.execute(f"SELECT as_of FROM temp.main.{_SETTING}").fetchone()[0]) if found else None

    def summary(self) -> dict[str, object]:
        ahead, masked = self._con.execute(f"SELECT count(*), count(*) FILTER (WHERE masked) FROM temp.main.{_AHEAD}").fetchone()
        return {"基準時刻": self._as_of.isoformat(timespec="minutes"), "時刻の決め方": BASIS, "まだ走っていないレース": int(ahead),
                "レース前の版が無く結果の列を伏せたレース": int(masked)}

    def _views(self) -> dict[str, str]:
        """表の名前 → 一時ビューの SELECT。元DB に無い表のビューは作らない。"""
        makers = {**{table: self._odds_header for table in _ODDS_HEADERS}, **{table: self._odds_child for table in _ODDS_CHILDREN},
                  **{table: self._report for table in _REPORTS}, **{table: self._weight for table in _WEIGHT_TABLES},
                  **{table: self._result for table in _RESULT_TABLES}, "se": self._entries, "ra": self._races}
        return {table: make(table) for table, make in makers.items() if self._columns(table)}

    def _ahead_sql(self) -> str:
        """まだ走っていないレース（鍵6列）と、枠順が見える時刻か（``numbered``）、出走馬名表の行があるか（``named``）、馬番のある行があるか
        （``drawn``）、結果の入った行を伏せて見せるか（``masked``）、馬体重の速報が見えるか（``weighed``）。"""
        key = ", ".join(keys.q(name) for name in keys.RACE_KEY)
        post = f"nullif(nullif(trim({keys.q('発走時刻')}), ''), '0000')"
        day = f"{keys.q('開催年')} || {keys.q('開催月日')}"
        nothing = f"SELECT {key}, FALSE AS named, FALSE AS drawn, FALSE AS settled, TRUE AS found FROM {self._base('ra')} WHERE FALSE"
        no_number = f"{keys.q('馬番')} = '{_NO_NUMBER}'"
        is_entry = f"{keys.q('データ区分')} IN {keys.sql_list(_ENTRY_STAGES)}"
        entries = (f"SELECT {key}, bool_or({no_number}) AS named, bool_or(NOT {no_number}) AS drawn, "
                   f"bool_or(NOT {no_number} AND NOT {is_entry}) AS settled, TRUE AS found "
                   f"FROM {self._base('se')} WHERE {day} >= '{self._stamp[:8]}' GROUP BY {key}") if self._columns("se") else nothing
        weights = (f"SELECT {key}, bool_or({self._announced_by('t')}) AS timed, bool_or(t.{keys.q(_ANNOUNCED)} <> '{_NO_TIME}') AS timed_rows "
                   f"FROM {self._base('wh')} AS t GROUP BY {key}") if self._columns("wh") else f"SELECT {key}, FALSE AS timed, FALSE AS timed_rows FROM {self._base('ra')} WHERE FALSE"
        draw_at = f"strftime(strptime({day}, '%Y%m%d') - INTERVAL {24 - _DRAW_HOURS_BEFORE_RACE_DAY} HOUR, '%Y%m%d%H%M')"
        return f"""
        WITH posts AS (
            SELECT {key}, max({day} || coalesce({post}, '{_UNKNOWN_POST}')) AS post_at, max({draw_at}) AS draw_at
            FROM {self._base('ra')} GROUP BY {key}
        ), flagged AS (
            SELECT {", ".join(f"p.{keys.q(name)}" for name in keys.RACE_KEY)}, p.draw_at <= '{self._stamp}' AS numbered,
                   coalesce(e.named, FALSE) AS named, coalesce(e.drawn, FALSE) AS drawn, coalesce(e.settled, FALSE) AS settled,
                   {self._weighed_sql('w')} AS weighed
            FROM posts AS p
            LEFT JOIN ({entries}) AS e USING ({key})
            LEFT JOIN ({weights}) AS w USING ({key})
            WHERE p.post_at > '{self._stamp}'
        )
        SELECT * EXCLUDE (settled), settled AND (numbered OR NOT named) AS masked FROM flagged
        """

    def _weighed_sql(self, alias: str) -> str:
        """馬体重が見える条件。発表時刻の入った速報があればその時刻、無ければ（発表時刻が入っていない・速報そのものが無い）発走の決めた分数前から。"""
        weigh_at = f"strftime(strptime(post_at, '%Y%m%d%H%M') - INTERVAL {_WEIGHT_MINUTES_BEFORE_POST} MINUTE, '%Y%m%d%H%M')"
        return f"CASE WHEN coalesce({alias}.timed_rows, FALSE) THEN coalesce({alias}.timed, FALSE) ELSE {weigh_at} <= '{self._stamp}' END"

    def _odds_header(self, table: str) -> str:
        return (f"SELECT t.* FROM {self._base(table)} AS t {self._ahead_join()} "
                f"WHERE {self._not_ahead()} OR (t.{keys.q('データ区分')} IN {keys.sql_list(_OPEN_ODDS_STAGES)} AND {self._announced_by('t')})")

    def _odds_child(self, table: str) -> str:
        return f"SELECT t.* FROM {self._base(table)} AS t {self._ahead_join()} WHERE {self._not_ahead()} OR {self._announced_by('t')}"

    def _report(self, table: str) -> str:
        return f"SELECT t.* FROM {self._base(table)} AS t WHERE {self._seen('t')}"

    def _weight(self, table: str) -> str:
        return f"SELECT t.* FROM {self._base(table)} AS t {self._ahead_join()} WHERE {self._not_ahead()} OR a.weighed"

    def _result(self, table: str) -> str:
        return f"SELECT t.* FROM {self._base(table)} AS t {self._ahead_join()} WHERE {self._not_ahead()}"

    def _entries(self, table: str) -> str:
        """出走の行。まだ走っていないレースは、レース前の形の行だけ（枠順が見える時刻なら馬番のある行、その前なら出走馬名表の行）。
        残っているのが結果の入った行だけなら、あとで決まる列を伏せて見せる。枠順の見えない時刻は、馬番と枠番も未定にする。"""
        is_entry = f"t.{keys.q('データ区分')} IN {keys.sql_list(_ENTRY_STAGES)}"
        no_number = f"t.{keys.q('馬番')} = '{_NO_NUMBER}'"
        masked = f"NOT ({self._not_ahead()}) AND NOT ({is_entry})"
        unnumbered = f"NOT ({self._not_ahead()}) AND NOT a.numbered AND NOT a.named"
        present = self._columns(table)
        hidden = [f"CASE WHEN {unnumbered} THEN '{value}' ELSE t.{keys.q(column)} END AS {keys.q(column)}"
                  for column, value in (("馬番", _NO_NUMBER), ("枠番", _NO_FRAME)) if column in present]
        weights = [f"CASE WHEN {masked} AND NOT a.weighed THEN '' ELSE t.{keys.q(column)} END AS {keys.q(column)}"
                   for column in _ENTRY_WEIGHTS if column in present]
        replaced = ", ".join([self._masks(table, masked, _ENTRY_BLANKS, _ENTRY_ZEROS), *weights, *hidden])
        shown = f"CASE WHEN a.numbered AND a.drawn THEN NOT ({no_number}) WHEN NOT a.numbered AND a.named THEN {no_number} ELSE TRUE END"
        return (f"SELECT t.* REPLACE ({replaced}) FROM {self._base(table)} AS t {self._ahead_join()} "
                f"WHERE {self._not_ahead()} OR {shown}")

    def _races(self, table: str) -> str:
        """レースの行。まだ走っていないレースの、結果の入った行（データ区分が出走馬名表・出馬表でない行）を伏せ、天候と馬場状態は、
        見えていた天候馬場状態の速報の値にする。"""
        masked = f"NOT ({self._not_ahead()}) AND t.{keys.q('データ区分')} NOT IN {keys.sql_list(_ENTRY_STAGES)}"
        present = self._columns(table)
        going = [f"CASE WHEN {masked} THEN {self._going_value(column, source)} ELSE t.{keys.q(column)} END AS {keys.q(column)}"
                 for column, source in _RACE_GOING.items() if column in present]
        replaced = ", ".join([self._masks(table, masked, (), _RACE_ZEROS), *going])
        return f"SELECT t.* REPLACE ({replaced}) FROM {self._base(table)} AS t {self._ahead_join()} {self._going_joins()}"

    def _going_value(self, column: str, source: str) -> str:
        """まだ走っていないレースの天候・馬場状態の値。見えている速報があればその値。速報が DB に1つも無い開催日は、当日だけレースの行の値。"""
        same_day = f"t.{keys.q('開催年')} || t.{keys.q('開催月日')} = '{self._stamp[:8]}'"
        if not self._columns(_GOING_TABLE):
            return f"CASE WHEN {same_day} THEN t.{keys.q(column)} ELSE '{_NO_GOING}' END"
        return f"coalesce(g.{keys.q(source)}, CASE WHEN m.found IS NULL AND {same_day} THEN t.{keys.q(column)} ELSE '{_NO_GOING}' END)"

    def _going_joins(self) -> str:
        """開催日・競馬場ごとの、見えているいちばん新しい天候馬場状態の速報（``g``）と、速報が1つでもある開催日（``m``）をつなぐ。
        速報の行は、変わった項目だけに値が入る（天候の変更の行は馬場状態が未発表の値）ので、列ごとに、値の入ったいちばん新しい行を使う。"""
        if not self._columns(_GOING_TABLE):
            return ""
        key = ", ".join(keys.q(name) for name in _MEETING_KEY)
        latest = ", ".join(f"arg_max(w.{keys.q(source)}, w.{keys.q(_ANNOUNCED)}) FILTER (WHERE w.{keys.q(source)} <> '{_NO_GOING}') AS {keys.q(source)}"
                           for source in _RACE_GOING.values())
        seen = f"SELECT {key}, {latest} FROM {self._base(_GOING_TABLE)} AS w WHERE {self._seen('w')} GROUP BY {key}"
        known = f"SELECT DISTINCT {key}, TRUE AS found FROM {self._base(_GOING_TABLE)}"
        return f"LEFT JOIN ({seen}) AS g ON {self._meeting_on('g')} LEFT JOIN ({known}) AS m ON {self._meeting_on('m')}"

    @staticmethod
    def _meeting_on(alias: str) -> str:
        return " AND ".join(f"{alias}.{keys.q(name)} = t.{keys.q(name)}" for name in _MEETING_KEY)

    def _masks(self, table: str, masked: str, blanks: Sequence[str], zeros: Sequence[str]) -> str:
        """``REPLACE`` の中身。``masked`` の条件の行で、``blanks`` の列を空に、``zeros`` の列を同じ桁数の 0 に、データ区分を出馬表にする。"""
        present = self._columns(table)
        parts = [f"CASE WHEN {masked} THEN '{_MASKED_STAGE}' ELSE t.{keys.q('データ区分')} END AS {keys.q('データ区分')}"]
        parts += [f"CASE WHEN {masked} THEN '' ELSE t.{keys.q(column)} END AS {keys.q(column)}" for column in blanks if column in present]
        parts += [f"CASE WHEN {masked} THEN repeat('0', length(t.{keys.q(column)})) ELSE t.{keys.q(column)} END AS {keys.q(column)}"
                  for column in zeros if column in present]
        return ", ".join(parts)

    def _seen(self, alias: str) -> str:
        """速報の行が見える条件: ``as_of`` の日より前の開催日の行か、発表時刻が ``as_of`` 以前の行か、``as_of`` の日の、発表時刻の入っていない行
        （その日の初めの状態）。"""
        day = f"{alias}.{keys.q('開催年')} || {alias}.{keys.q('開催月日')}"
        first_of_day = f"({day} = '{self._stamp[:8]}' AND {alias}.{keys.q(_ANNOUNCED)} = '{_NO_TIME}')"
        return f"({day} < '{self._stamp[:8]}' OR {self._announced_by(alias)} OR {first_of_day})"

    def _announced_by(self, alias: str) -> str:
        """発表時刻（発表月日時分。MMDDhhmm）が ``as_of`` 以前。年は開催年から決める（月日が開催月日より後なら、前の年の発表）。
        発表時刻の入っていない行（``00000000`` など）は、見えない側に倒す。"""
        announced = f"{alias}.{keys.q(_ANNOUNCED)}"
        year = (f"CASE WHEN substr({announced}, 1, 4) > {alias}.{keys.q('開催月日')} "
                f"THEN CAST(CAST({alias}.{keys.q('開催年')} AS INTEGER) - 1 AS VARCHAR) ELSE {alias}.{keys.q('開催年')} END")
        return f"(length({announced}) = 8 AND {announced} <> '{_NO_TIME}' AND ({year}) || {announced} <= '{self._stamp}')"

    def _ahead_join(self) -> str:
        return f"LEFT JOIN temp.main.{_AHEAD} AS a ON " + " AND ".join(f"a.{keys.q(name)} = t.{keys.q(name)}" for name in keys.RACE_KEY)

    @staticmethod
    def _not_ahead() -> str:
        return f"a.{keys.q(keys.RACE_KEY[0])} IS NULL"

    def _base(self, table: str) -> str:
        """元DB の表そのもの（同じ名前の一時ビューに隠されないよう、DB の名前から書く）。"""
        return f"{keys.q(self._catalog)}.main.{keys.q(table)}"

    def _columns(self, table: str) -> set[str]:
        """元DB のその表の列の名前（表が無ければ空）。"""
        rows = self._con.execute("SELECT column_name FROM duckdb_columns() WHERE database_name = ? AND schema_name = 'main' AND table_name = ?",
                                 [self._catalog, table]).fetchall()
        return {name for (name,) in rows}
