"""入口（下ごしらえ）: 元DB の写しから、研究の材料の元になる5つの表を、研究に使ってよい最後の日までの分だけ取り出す。

    uv run python research/帯狙いの検証2027/cycles/source_tables.py <元DB の写し> [<書き出すフォルダ>]

- 渡すのは元DB の写し（元DB そのものは渡さない）。写すのも取り出すのも、発走前の通知の止まっている時間にする（取り出しは1分かからない）。
- もうある表は作り直さない（作り直すときは、消してから動かす）。
- 封をした期間の行は、ここで落とす（書き出す前にもう一度、日付を確かめる）。
出るもの（Git 対象外）: 既定では ``reports/帯狙い/2027検証/cache/研究用の元データ/`` の ``出走``・``レース``・``指数の元の出走``・``マイニング予想``・``除外``（どれも parquet）
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from 共通.ability.run_source import RunSource  # noqa: E402
from 共通.db import open_db  # noqa: E402
from 共通.facts import ensure_facts  # noqa: E402

from 帯狙いの検証2027.cycles.full_speed import full_speed  # noqa: E402
from 帯狙いの検証2027.cycles.material_runs import SOURCE  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import RESEARCH_LAST_DAY, check_research_dates  # noqa: E402

#: 最初の年（調教や指数の元になる走を、学ぶ年より前から読む）。
FIRST_DAY = date(2011, 1, 1)
_LAST = f"{RESEARCH_LAST_DAY:%Y%m%d}"
_RUN_COLUMNS = ("race_id", "race_date", "venue_code", "race_no", "track_code", "surface", "course", "distance_m", "condition_order", "class_order", "grade_code", "field_size",
                "first3f", "last3f_race", "frame_no", "horse_no", "horse_id", "sex", "age", "jockey_code", "trainer_code", "carried", "body_weight", "popularity", "win_odds",
                "ran", "finish", "finish_time", "time_diff", "corner1", "corner2", "corner3", "corner4", "last3f", "style_order", "place_payout")
#: 元DB のレースの鍵の列（つなぐと race_id になる）。
_RACE_KEYS = ('"開催年"', '"開催月日"', '"競馬場コード"', '"開催回[第N回]"', '"開催日目[N日目]"', '"レース番号"')


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full_speed()
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else SOURCE
    folder.mkdir(parents=True, exist_ok=True)
    builders = {"出走": _runs, "レース": _races, "指数の元の出走": _figure_source, "マイニング予想": _mining, "除外": _exclusions}
    with open_db(sys.argv[1], use_lock=False) as con:
        for name, builder in builders.items():
            path = folder / f"{name}.parquet"
            if path.exists():
                print({"表": name, "作り直さない": str(path)}, flush=True)
                continue
            table, days = builder(con)
            check_research_dates(days, f"取り出した {name} の表")
            table.to_parquet(path, index=False)
            print({"表": name, "行": len(table), "最初の日": f"{days.min():%Y-%m-%d}", "最後の日": f"{days.max():%Y-%m-%d}"}, flush=True)


def _runs(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """出走の表（本体の事実表の列のうち、材料づくりが使うもの）。"""
    table = con.execute(f"SELECT {', '.join(_RUN_COLUMNS)} FROM {ensure_facts(con)} WHERE race_date <= '{RESEARCH_LAST_DAY}'").df()
    return table, pd.to_datetime(table["race_date"])


def _races(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """レースの表（発走時刻・天候・馬場状態）。"""
    names = dict(zip(("y", "md", "venue_code", "kai", "nichi", "race_no"), _RACE_KEYS, strict=True))
    names |= {"post": '"発走時刻"', "weather": '"天候コード"', "turf_going": '"芝馬場状態コード"', "dirt_going": '"ダート馬場状態コード"', "kubun": '"データ区分"'}
    table = con.execute(f"SELECT {', '.join(f'{column} AS {name}' for name, column in names.items())} FROM ra "
                        f"WHERE \"開催年\" || \"開催月日\" <= '{_LAST}' AND \"開催年\" >= '{FIRST_DAY.year}'").df()
    return table, pd.to_datetime(table["y"] + table["md"], format="%Y%m%d")


def _figure_source(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """スピード指数の元になる出走の表（本体の ``RunSource`` が読む形）。"""
    table = RunSource(con).read(FIRST_DAY)
    days = pd.to_datetime(table["race_date"])
    kept = (days <= pd.Timestamp(RESEARCH_LAST_DAY)).to_numpy()
    return table[kept], days[kept]


def _mining(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """マイニング予想（タイム型の予想走破タイムと誤差・対戦型の予測スコア）を、馬ごとに1行にする。"""
    race_id, same_race = " || ".join(f"h.{key}" for key in _RACE_KEYS), " AND ".join(f"h.{key} = c.{key}" for key in _RACE_KEYS)
    chosen = f"WHERE h.\"開催年\" || h.\"開催月日\" <= '{_LAST}' AND c.\"馬番\" NOT IN ('00', '')"
    table = con.execute(f"""
        WITH time_type AS (
            SELECT {race_id} AS race_id, c."馬番" AS horse_no, h."データ区分" AS dm_kind, h."データ作成年月日" AS dm_made_day, h."データ作成時分" AS dm_made_time,
                   TRY_CAST(c."予想走破タイム" AS INTEGER) AS dm_time, TRY_CAST(c."予想誤差(信頼度)＋" AS INTEGER) AS dm_plus, TRY_CAST(c."予想誤差(信頼度)－" AS INTEGER) AS dm_minus
            FROM dm h JOIN "dm__マイニング予想" c ON {same_race} {chosen}
        ), match_type AS (
            SELECT {race_id} AS race_id, c."馬番" AS horse_no, h."データ区分" AS tm_kind, h."データ作成年月日" AS tm_made_day, h."データ作成時分" AS tm_made_time,
                   TRY_CAST(c."予測スコア" AS INTEGER) AS tm_score
            FROM tm h JOIN "tm__マイニング予想" c ON {same_race} {chosen}
        )
        SELECT COALESCE(a.race_id, b.race_id) AS race_id, COALESCE(a.horse_no, b.horse_no) AS horse_no, a.* EXCLUDE (race_id, horse_no), b.* EXCLUDE (race_id, horse_no)
        FROM time_type a FULL OUTER JOIN match_type b ON a.race_id = b.race_id AND a.horse_no = b.horse_no
        ORDER BY 1, 2""").df()
    return table, pd.to_datetime(table["race_id"].str[:8], format="%Y%m%d")


def _exclusions(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.Series]:
    """競走馬除外情報（出馬投票の受付順・出走区分・除外状態）。"""
    table = con.execute(f"""
        SELECT {' || '.join(_RACE_KEYS)} AS race_id, strptime("開催年" || "開催月日", '%Y%m%d')::DATE AS race_date, "血統登録番号" AS horse_id,
               CAST("出馬投票受付順番" AS INTEGER) AS vote_order, "出走区分" AS entry_kind, "除外状態区分" AS excluded_kind
        FROM jg WHERE "データ区分" <> '0' AND "開催年" || "開催月日" <= '{_LAST}' ORDER BY 1, 3, 4""").df()
    return table, pd.to_datetime(table["race_date"])


if __name__ == "__main__":
    main()
