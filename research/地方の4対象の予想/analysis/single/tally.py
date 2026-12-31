"""単勝の狙い馬の選び方の成績を数える部品（馬の表を読む・馬を選ぶ・成績・幅・レースの型）。

馬の表（``load`` か south_seen.board）の列: race_id・horse_no・date・period・p（予想の勝つ確率）・win（買う時刻の単勝オッズ）・drift（オッズの動きの予想）・
ev_close（締め切りの見立ての期待値。条件を付けない全部の馬の値）・rank（買う時刻の人気）・back（単勝を 1 買ったときの戻り）・place_back（複勝を 1 買ったときの戻り）・refund（返還の馬）。
south_seen.board の表には、p_kind（通知がレースの型を決めるのに使う勝つ確率）もある。
回収率は、単勝を同じ額ずつ買ったとき。返還の馬は、買わなかったものとして数えない。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import places

import close_value  # noqa: E402
import race_kind  # noqa: E402
from aim_rule import AimRule  # noqa: E402

KEYS = ["race_id", "horse_no"]
#: 幅を出すときの、数え直しの回数と乱数の種。
ROUNDS, SEED = 2000, 1
#: 「高い払戻に頼っていないか」を見るときに除く件数。
TOP_HITS = (5, 10)
#: 期待値だけで選ぶ形を数えるときの、確率の下限。
BASE_CHANCE = 0.01
#: 通知がレースの型を決めるのに使う勝つ確率の列（south_seen.board の表だけが持つ）。無い表では、予想の勝つ確率 p で型を決める。
KIND_CHANCE = "p_kind"


def load(target: str, minutes: int = places.MINUTES, form: str = "both", teacher: str = "teacher") -> pd.DataFrame:
    """s02・s03 が作った表から、数える馬の表を作る。勝ち馬のいるレースの、先生の確率のある馬だけ。``teacher`` は先生の表の名前（通知の形なら teacher-notice）。"""
    folder = places.folder(target)
    table = pd.read_parquet(folder / f"table-K{minutes}.parquet").merge(pd.read_parquet(folder / f"{teacher}-K{minutes}.parquet"), on=KEYS, how="left")
    decided = table.groupby("race_id")["finish"].transform(lambda part: (part == 1).sum()) > 0
    table = table[decided & table[f"p_{form}"].notna()].copy()
    table["p"], table["back"], table["place_back"] = table[f"p_{form}"], table["win_pay"] / 100.0, table["place_pay"] / 100.0
    table[close_value.COLUMN] = close_value.values(table["p"], table["win"], table["drift"], close_value.ANY)
    table["rank"] = table.groupby("race_id")["m"].rank(ascending=False, method="first")
    table["period"] = [places.period_of(target, date) for date in table["date"]]
    return table


def picked(table: pd.DataFrame, line: float = close_value.LINE, chance: float = BASE_CHANCE, stay: float | None = None, now: bool = False) -> pd.DataFrame:
    """選んだ馬の行（1レース1頭）。選ぶ値が ``line`` 以上・予想の勝つ確率が ``chance`` 以上・（``stay`` を渡せば）オッズの動きの予想が ``stay`` 以上の馬のうち、選ぶ値がいちばん高い馬。

    選ぶ値は、締め切りの見立ての期待値。``now`` なら、今のオッズの期待値（予想の勝つ確率 × 買う時刻のオッズ。close_value.py の ``now`` の決まりと同じ）。
    """
    able = table[table["p"] >= chance]
    if stay is not None:
        able = able[able["drift"] >= stay]
    if now:
        able = able.assign(**{close_value.COLUMN: able["p"] * able["win"]})
    found = close_value.picks(able, line)
    chosen = pd.DataFrame({"race_id": found.index, "horse_no": found.to_numpy()})
    return table.merge(chosen, on=KEYS, how="inner")


def top_chances(table: pd.DataFrame) -> pd.Series:
    """レースごとの、勝つ確率1位の馬の確率（race_id → 値。通知の型の決まり race_kind.py と同じ式）。

    確率は、列 ``KIND_CHANCE`` があればその列（その値の無い馬 = 走らなかった馬は除く）、無ければ p。
    """
    known = table[table[KIND_CHANCE].notna()] if KIND_CHANCE in table else table.assign(**{KIND_CHANCE: table["p"]})
    return race_kind.top_chance(known[KIND_CHANCE], known["race_id"])


def open_races(table: pd.DataFrame) -> pd.DataFrame:
    """固い型でないレースの馬だけ（線は通知と同じ）。型を決められないレースは入れない。"""
    return table[table["race_id"].map(top_chances(table)) < race_kind.FIRM_LINE]


def by_rule(table: pd.DataFrame, rule: AimRule) -> pd.DataFrame:
    """決まりのとおりに選んだ馬の行（1レース1頭）。固い型では選ばない決まりなら、固い型のレースを先に除く。"""
    return picked(open_races(table) if rule.open_only else table, rule.line, rule.chance_min, rule.stay, rule.now)


def of_venue(table: pd.DataFrame, code: str, target: str) -> pd.DataFrame:
    """その競馬場の番号のレースの馬だけ。空の番号は、競馬場だけの決まりの無い競馬場のレースの全部。"""
    venues = table["race_id"].map(close_value.venue_of)
    own = [name for name in close_value.rules_of(target) if name]
    return table[venues == code] if code else table[~venues.isin(own)]


def by_rules(table: pd.DataFrame, target: str) -> pd.DataFrame:
    """通知と同じ決まりで選んだ馬の行（1レース1頭）。競馬場だけの決まりのある競馬場のレースには、その決まりを使う（close_value.rule_of と同じ）。"""
    return pd.concat([by_rule(of_venue(table, code, target), rule) for code, rule in close_value.rules_of(target).items()], ignore_index=True)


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
