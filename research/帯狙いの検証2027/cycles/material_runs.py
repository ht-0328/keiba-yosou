"""新しい材料の元になる出走の表（平地・出走した馬。研究の最後の日まで）を読み、馬ごとの基本の量を付ける。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.paths import CACHE
from .harville_top3 import harville_top3
from .research_period import check_research_dates

#: 元DB の写しから取り出した表の置き場所（``出走.parquet``・``レース.parquet``。Git 対象外）。
SOURCE = CACHE / "研究用の元データ"
#: 同じ日の先のレースの結果を使ってよいのは、そのレースの発走がこの分数より前のときだけ（確定して発表されるまでの時間を見込む）。
KNOWN_MINUTES = 25
#: レースのあとにしか分からない列（未来を消す試験で、消す列）。
RESULT_COLUMNS = ("finish", "finish_time", "time_diff", "corner1", "corner2", "corner3", "corner4", "last3f", "first3f", "last3f_race", "win_odds", "popularity",
                  "place_payout", "style_order", "condition_order")
_FLAT = ("芝", "ダート")


def research_runs(source: Path = SOURCE) -> pd.DataFrame:
    """平地の、出走した馬の表（発走時刻の順）。``prepared`` を通した形で返す。"""
    runs = pd.read_parquet(source / "出走.parquet")
    races = pd.read_parquet(source / "レース.parquet")
    races["race_id"] = races["y"] + races["md"] + races["venue_code"] + races["kai"] + races["nichi"] + races["race_no"].str.zfill(2)
    posts = races.drop_duplicates("race_id").set_index("race_id")["post"]
    runs["post"] = runs["race_id"].map(posts)
    check_research_dates(runs["race_date"], "研究用の出走の表")
    return prepared(runs)


def prepared(runs: pd.DataFrame) -> pd.DataFrame:
    """出走の表（``race_id``・``race_date``・``post``（HHMM）と出走・結果の列）に、材料づくりで使う量を付けて、発走時刻・馬番の順に並べる。

    足す列: ``date``・``when``（発走の日時）・``x_in``（馬番の位置。0 = 内、1 = 外）・``x_front``（4コーナーの位置。0 = 先頭、1 = 最後方）・
    ``x_early``（最初のコーナーの位置）・``rel_finish``（着順の位置。0 = 1着）・``placed``（3着以内）・``q``（確定の単勝の市場の勝率）・
    ``p_place``（市場から見た3着以内の確率）・``res``（3着以内 − 市場から見た確率）。結果の無い行（これから走るレース）は、結果から作る列が NaN。
    """
    frame = runs[runs["surface"].isin(_FLAT) & runs["ran"].astype(bool)].copy()
    frame["date"] = pd.to_datetime(frame["race_date"])
    post = frame["post"].fillna("0000").astype(str).str.zfill(4)
    frame["when"] = frame["date"] + pd.to_timedelta(post.str[:2].astype(int), unit="h") + pd.to_timedelta(post.str[2:].astype(int), unit="m")
    frame = frame.sort_values(["when", "race_id", "horse_no"], kind="stable").reset_index(drop=True)
    size = frame.groupby("race_id", sort=False)["horse_no"].transform("size").astype(float)
    span = (size - 1.0).where(size > 1.0)
    order = frame.groupby("race_id", sort=False)["horse_no"].rank(method="first") - 1.0
    frame["x_in"] = order / span
    finish, corner4 = frame["finish"].astype(float), frame["corner4"].astype(float)
    early = frame[["corner1", "corner2", "corner3", "corner4"]].astype(float).bfill(axis=1).iloc[:, 0]
    frame["x_front"] = ((corner4 - 1.0) / span).clip(0.0, 1.0)
    frame["x_early"] = ((early - 1.0) / span).clip(0.0, 1.0)
    frame["rel_finish"] = ((finish - 1.0) / span).clip(0.0, 1.0)
    frame["placed"] = (finish <= 3).astype(float).where(finish.notna())
    inverse = 1.0 / frame["win_odds"].where(frame["win_odds"] > 0)
    frame["q"] = inverse / inverse.groupby(frame["race_id"], sort=False).transform("sum")
    frame["p_place"] = frame.groupby("race_id", sort=False)["q"].transform(_top3)
    frame["res"] = frame["placed"] - frame["p_place"]
    return frame


def blinded(runs: pd.DataFrame, race_id: str) -> pd.DataFrame:
    """``race_id`` の買い目を決める時点で見えていた形の表: その日より後のレースを消し、発走が ``KNOWN_MINUTES`` 分前より後のレースは結果の列を消す。

    ``runs`` は ``prepared`` の前の形（``post`` の付いた出走の表）。未来を消しても材料が変わらないことを確かめる試験が使う。
    """
    frame = runs.copy()
    date = pd.to_datetime(frame["race_date"])
    post = frame["post"].fillna("0000").astype(str).str.zfill(4)
    when = date + pd.to_timedelta(post.str[:2].astype(int), unit="h") + pd.to_timedelta(post.str[2:].astype(int), unit="m")
    target = when[frame["race_id"] == race_id].iloc[0]
    frame = frame[date <= target.normalize()].copy()
    unknown = (when[frame.index] > target - pd.Timedelta(minutes=KNOWN_MINUTES)).to_numpy()
    for name in RESULT_COLUMNS:
        if name in frame.columns:
            frame[name] = frame[name].astype(float).where(~unknown)
    return frame


def _top3(win: pd.Series) -> np.ndarray:
    """1レースの、市場から見た3着以内の確率（単勝の無い馬は NaN）。"""
    result = np.full(len(win), np.nan)
    known = win.notna().to_numpy()
    if known.sum() >= 4:
        result[known] = harville_top3(win.to_numpy()[known])
    return result
