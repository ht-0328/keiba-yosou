"""高知ファイナルの本番: 判断する1レースの、馬の材料の表（kochi/k01_table.py の表の、そのレースの行と同じ形）を作る。

材料の出どころと作り方は k01_table.py と同じ。違うのは、その日の事実表（kochi_day.write が置いたフォルダ）から、そのレースの行だけを作るところ。
- 今の本番の道具の材料（FinalFeatures）: そのレースの馬の走と、直近の走だけで作る（道具の ``focus``。全部の走で作ったときと同じ値になる）。
- 能力の予想（a_*）: オッズを使わない材料の表（a01_features.build）を、その日の事実表で作り直し、年ごとのモデル（朝の準備が学んだもの）を当てる。
- 着順より評価できるかの材料（g_*）: past_runs.materials を、そのレースの馬の走だけに絞って呼ぶ。
- 「相手」の材料（n_*）は、決めた方式が使わないので、空のまま（並行記録の表と同じ）。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

import live_places

KOCHI_FOLDER = live_places.ANALYSIS / "kochi"
if str(KOCHI_FOLDER) not in sys.path:
    sys.path.insert(0, str(KOCHI_FOLDER))

import here  # noqa: E402
import a01_features  # noqa: E402
import common  # noqa: E402
import k01_table  # noqa: E402
import linear_model  # noqa: E402
import past_runs  # noqa: E402

from 高知ファイナルの買い目.final_columns import FEATURES, RAW_COLUMNS  # noqa: E402
from 高知ファイナルの買い目.final_features import FinalFeatures  # noqa: E402

KEYS = ["race_id", "horse_no"]
#: 人気ごとの3着以内率を数える走（k01_table.tool_materials と同じ。あとの成績を見ない）。
RATES_UNTIL = "2020-01-01"
#: オッズが届いていないレースで、材料に使う走の条件（単勝オッズがある）を通すために入れる値。材料の値には使われない。
NO_ODDS = 1.0
#: past_runs の SQL の、馬を選ぶ条件（高知を走ったことのある馬の全部）。そのレースの馬だけに絞るときに、ここを差し替える。
_ALL_HORSES = "where venue_code = '54' and race_date < '{end}'"


def all_files(facts: Path) -> Path:
    """その日の事実表のフォルダの、全部のファイルを指す名前（DuckDB が1つの表として読む）。"""
    return facts / "*.parquet"


def kochi_runs(facts: Path) -> pd.DataFrame:
    """その日の事実表の、高知の全部の走（k01_table.kochi_runs と同じ列）。"""
    con = duckdb.connect()
    con.execute("set threads = 4")
    return con.execute(f"select {', '.join(RAW_COLUMNS)}, abnormal from '{all_files(facts).as_posix()}' where venue_code = '{here.KOCHI}' order by race_id, horse_no").df()


def tool_rows(runs: pd.DataFrame, race_id: str, win: Mapping[int, float]) -> pd.DataFrame:
    """今の道具の材料の、そのレースの行。``win`` は 馬番 → 買う時刻の単勝オッズ（届いていなければ空。走る馬の全部を残す）。"""
    features = FinalFeatures()
    rates = features.popularity_rates(runs[runs["race_date"].astype(str) < RATES_UNTIL])
    runs = runs.copy()
    mine = runs["race_id"] == race_id
    runs["win_odds"] = pd.to_numeric(runs["win_odds"], errors="coerce").astype(float)          # 当日の速報の行は、値の無い所が pd.NA のことがある
    runs.loc[mine, "win_odds"] = runs.loc[mine, "horse_no"].astype(int).map(dict(win)).to_numpy() if win else NO_ODDS
    table = features.build(runs, rates, focus=race_id)
    table["ran"] = True
    return table[list(dict.fromkeys([*k01_table.KEEP, *FEATURES]))]


def model_file(year: int, family: str) -> Path:
    return common.DATA / "models" / str(year) / f"{family}.txt"


def model_year(year: int) -> int:
    """その年のモデルが無ければ、手元にある、いちばん新しい年のもの（年の初めに、朝の準備がまだ学んでいないとき）。"""
    known = sorted(int(folder.name) for folder in (common.DATA / "models").iterdir() if folder.name.isdigit() and int(folder.name) <= year
                   and all(model_file(int(folder.name), name).exists() for name in k01_table.ABILITIES))
    if not known:
        raise FileNotFoundError(f"能力の予想のモデルがありません: {common.DATA / 'models'}")
    return known[-1]


@contextmanager
def with_today_trend(race_id: str) -> Iterator[None]:
    """a01_features が、まだ走っていないレースにも「当日の傾向」（同じ日・同じ競馬場の、前のレースの勝ち馬の位置と枠）を付けるようにする。

    a01_features.day_bias は、勝ち馬のいるレースにしか行を作らない（研究では、どのレースも走り終えている）。そのままだと、これから走るレースの
    当日の傾向が空になり、研究と違う予想になる。そこで、a01_features が読み込んだ表の中でだけ、このレースの1頭に「仮の勝ち馬」の印を置く。
    当日の傾向は「前のレースまでの合計 = その日の合計 − 自分のレースの分」で作るので、仮の値は引かれて残らない。ほかの材料も、どれも
    その走より前の走・前の日の分だけから作るので、このレースの行の値は変わらない（過去のレースで、走り終えた表から作った値と同じになるのを確かめた）。
    印を置くのは a01_features に渡す表だけ。道具の材料・着順より評価できるかの材料には渡さない。
    """
    original = a01_features.load

    def load(facts: Path = common.FACTS) -> pd.DataFrame:
        frame = original(facts)
        mine = frame.index[(frame["race_id"] == race_id) & frame["ran"]]
        if len(mine) and not (frame.loc[mine, "finish"] == 1).any():
            frame.loc[mine[0], ["finish", "corner4"]] = [1, 1]
        return frame

    a01_features.load = load
    try:
        yield
    finally:
        a01_features.load = original


def ability_rows(facts: Path, race_id: str, notes: dict) -> pd.DataFrame:
    """能力の予想（a_lgb_win・a_lgb_top3・a_lgb_rank）の、そのレースの行。"""
    with with_today_trend(race_id):
        features = a01_features.build(facts)          # フォルダを渡すと、中の全部のファイルを1つの表として読む
    part = features[features["race_id"] == race_id].reset_index(drop=True)
    if part.empty:
        raise LookupError(f"{race_id}: オッズを使わない材料の表に、出走馬の行が無い")
    year = model_year(int(part["year"].iloc[0]))
    notes["能力の予想のモデルの年"] = year
    out = part[KEYS].copy()
    for family in k01_table.ABILITIES:
        model = lgb.Booster(model_str=model_file(year, family).read_text(encoding="utf-8"))
        out[f"a_{family}"] = model.predict(part[model.feature_name()])
    return out.astype({"horse_no": int})


@contextmanager
def only_horses_of(facts: Path, race_id: str) -> Iterator[None]:
    """past_runs が読む事実表を、その日の事実表にして、馬をそのレースの出走馬だけに絞る。"""
    if past_runs._SQL.count(_ALL_HORSES) != 1:
        raise RuntimeError("past_runs の SQL の形が変わっています（馬を選ぶ条件が見つからない）")
    sql = past_runs._SQL
    stored, common.FACTS, past_runs._SQL = common.FACTS, facts, sql.replace(_ALL_HORSES, f"where race_id = '{race_id}'")
    try:
        yield
    finally:
        common.FACTS, past_runs._SQL = stored, sql


def past_rows(facts: Path, race_id: str, end: str) -> pd.DataFrame:
    """着順より評価できるかの材料（g_*）の、そのレースの行。``end`` は判断する日の次の日。"""
    with only_horses_of(all_files(facts), race_id):
        table = past_runs.materials(end)
    return table[table["race_id"] == race_id].astype({"horse_no": int}).reset_index(drop=True)


def unused_columns() -> list[str]:
    """決めた方式が使わない「相手」の材料の列（空のまま持つ）。"""
    return list(linear_model.GROUPS["相手"])


def table_rows(facts: Path, race_id: str, end: str, win: Mapping[int, float], notes: dict) -> pd.DataFrame:
    """そのレースの、馬の材料の表（k01_table.main が書く表と同じ列の作り方）。``facts`` は、その日の事実表のフォルダ（kochi_day.write が置いたもの）。"""
    table = tool_rows(kochi_runs(facts), race_id, win)
    table["horse_no"] = table["horse_no"].astype(int)
    table["is_target"] = True
    table = table.merge(ability_rows(facts, race_id, notes), on=KEYS, how="left")
    for name in k01_table.ABILITIES:
        table[f"a_{name}_c"] = table[f"a_{name}"] - table.groupby("race_id")[f"a_{name}"].transform("mean")
    table = table.assign(**{name: np.nan for name in unused_columns()})
    table = table.merge(past_rows(facts, race_id, end), on=KEYS, how="left")
    table = k01_table.race_shape(table)
    table["race_date"] = table["race_date"].dt.strftime("%Y-%m-%d")
    return table.sort_values(["race_date", "race_no", "horse_no"]).reset_index(drop=True)
