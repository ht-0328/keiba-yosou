"""単勝の狙い馬の選び方の成績を数える部品（馬の表を読む・馬を選ぶ・成績・幅・レースの型）。

馬の表（``load`` か south_seen.board）の列: race_id・horse_no・date・period・p（予想の勝つ確率）・win（買う時刻の単勝オッズ）・drift（オッズの動きの予想）・
ev_close（締め切りの見立ての期待値）・rank（買う時刻の人気）・back（単勝を 1 買ったときの戻り）・refund（返還の馬）。
回収率は、単勝を同じ額ずつ買ったとき。返還の馬は、買わなかったものとして数えない。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import places

import close_value  # noqa: E402
import race_kind  # noqa: E402

KEYS = ["race_id", "horse_no"]
#: 幅を出すときの、数え直しの回数と乱数の種。
ROUNDS, SEED = 2000, 1
#: 「高い払戻に頼っていないか」を見るときに除く件数。
TOP_HITS = (5, 10)


def load(target: str, minutes: int = places.MINUTES, form: str = "both", teacher: str = "teacher") -> pd.DataFrame:
    """s02・s03 が作った表から、数える馬の表を作る。勝ち馬のいるレースの、先生の確率のある馬だけ。``teacher`` は先生の表の名前（通知の形なら teacher-notice）。"""
    folder = places.folder(target)
    table = pd.read_parquet(folder / f"table-K{minutes}.parquet").merge(pd.read_parquet(folder / f"{teacher}-K{minutes}.parquet"), on=KEYS, how="left")
    decided = table.groupby("race_id")["finish"].transform(lambda part: (part == 1).sum()) > 0
    table = table[decided & table[f"p_{form}"].notna()].copy()
    table["p"], table["back"] = table[f"p_{form}"], table["win_pay"] / 100.0
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"])
    table["rank"] = table.groupby("race_id")["m"].rank(ascending=False, method="first")
    table["period"] = [places.period_of(target, date) for date in table["date"]]
    return table


def picked(table: pd.DataFrame, line: float = close_value.LINE, chance: float = close_value.CHANCE_MIN, stay: float | None = None) -> pd.DataFrame:
    """選んだ馬の行（1レース1頭）。締め切りの見立ての期待値が ``line`` 以上・予想の勝つ確率が ``chance`` 以上・（``stay`` を渡せば）オッズの動きの予想が ``stay`` 以上の馬のうち、期待値がいちばん高い馬。"""
    able = table[table["p"] >= chance]
    if stay is not None:
        able = able[able["drift"] >= stay]
    found = close_value.picks(able, line)
    chosen = pd.DataFrame({"race_id": found.index, "horse_no": found.to_numpy()})
    return table.merge(chosen, on=KEYS, how="inner")


def losing_streak(live: pd.DataFrame) -> int:
    """はずれが続いた、いちばん長い数（日付とレースの順）。"""
    lost = (live.sort_values(["date", "race_id"])["back"] == 0).astype(int)
    return int(lost.groupby((lost == 0).cumsum()).sum().max()) if len(lost) else 0


def stats(picks: pd.DataFrame, races: int) -> dict[str, float]:
    """成績。``races`` は、その期間の全レースの数（購入率の分母）。見込みの当たりは、予想の勝つ確率の合計。"""
    live = picks[~picks["refund"]]
    if live.empty:
        return {"頭": 0}
    back = live["back"].sort_values(ascending=False)
    without = {f"除{count}": back.iloc[count:].sum() / len(live) for count in TOP_HITS}
    return {"頭": len(live), "購入率": len(live) / races, "当たり": int((back > 0).sum()), "見込みの当たり": live["p"].sum(), "勝率": (back > 0).mean(), "回収率": back.mean(), **without,
            "買う時刻のオッズ": live["win"].median(), "平均人気": live["rank"].mean(), "最大連敗": losing_streak(live)}


def interval(picks: pd.DataFrame, rounds: int = ROUNDS) -> tuple[float, float]:
    """回収率の 95% の幅。開催日を入れ替えて数え直す（同じ日のレースは、まとめて入れ替える）。"""
    live = picks[~picks["refund"]]
    days = live.groupby("date")["back"].agg(["sum", "size"]).to_numpy()
    index = np.random.default_rng(SEED).integers(0, len(days), size=(rounds, len(days)))
    totals = days[index]
    values = totals[:, :, 0].sum(axis=1) / totals[:, :, 1].sum(axis=1)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def kinds(table: pd.DataFrame) -> pd.Series:
    """レースごとの型（race_id → 固い・高配当狙い・混戦）。線は通知と同じ（notice/race_kind.py）。型の ◎ は決めない。"""
    top = table.groupby("race_id")["p"].max()
    hole = table[table["rank"] >= race_kind.HOLE_RANK]
    outsiders = hole.groupby("race_id")["p"].sum().reindex(top.index).fillna(0.0)
    near = hole[hole["p"] >= race_kind.NEAR * hole["race_id"].map(top)].groupby("race_id").size().reindex(top.index).fillna(0)
    names = np.where(top >= race_kind.FIRM_LINE, race_kind.FIRM, np.where((outsiders >= race_kind.BIG_LINE) & (near > 0), race_kind.BIG, race_kind.EVEN))
    return pd.Series(names, index=top.index)
