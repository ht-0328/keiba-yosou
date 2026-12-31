"""レースの型（固い・高配当狙い・混戦）と、型ごとの ◎。◎ の決め方を、レースごとに変える。

- 固い … 勝つ確率1位の馬の確率が ``FIRM_LINE`` 以上。◎ は能力どおり（勝つ確率1位の馬）。
- 高配当狙い … 固くなくて、4番人気以下の馬の勝つ確率の合計が ``BIG_LINE`` 以上で、人気馬に勝てそうな穴馬（4番人気以下で、勝つ確率が1位の馬の ``NEAR`` 倍以上）がいる。
  ◎ はその穴馬。決めた方式が期待値で選んだ買う馬が4番人気以下ならその馬、そうでなければ、勝てそうな穴馬のうち期待値（勝つ確率 × 単勝オッズ）がいちばん高い馬。
- 混戦 … 残り。◎ は期待値で選ぶ。決めた方式が期待値で選んだ買う馬。買う馬が無ければ（見送りのレースなど）、勝つ確率が1位の馬の ``NEAR`` 倍以上の馬のうち、期待値がいちばん高い馬。

線と選び方は、保存済みの馬の表の「作る」「選ぶ」の期間で決めて、「最後」の期間で確かめた（summary/s04_race_kind.py。数字は reports/ の 印の比べ/レースの型.md）。
通知（outlook_marks.py）と、その確かめ（summary/）で、同じこの部品を使う。買い目は決めた方式のまま、1点も変えない。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import base

FIRM, BIG, EVEN = "固い", "高配当狙い", "混戦"
NAMES = (FIRM, BIG, EVEN)
#: 固い: 勝つ確率1位の馬の確率がこれ以上。
FIRM_LINE = 0.40
#: 高配当狙い: 4番人気以下の馬の勝つ確率の合計がこれ以上。
BIG_LINE = 0.50
#: 穴馬は、この人気から下。
HOLE_RANK = 4
#: 「人気馬に勝てそう」「◎ にしてよい」の下限。勝つ確率が、1位の馬のこの倍以上。
NEAR = 0.5
#: 型ごとの ◎ の決め方（通知に出す言い方）。
WAYS = {FIRM: "能力どおり、いちばん勝ちそうな馬", BIG: "人気馬に勝てそうな穴馬", EVEN: "期待値で選んだ馬"}
#: 買う馬を期待値で選ばない対象（交流重賞は、複勝を買う馬を市場の確率だけで決める）。型の ◎ に「決めた方式の買う馬」を使わない。
NOT_BY_VALUE = (base.GRADED,)
#: ``judged`` に渡す表の列。p は勝つ確率、own は「決めた方式が期待値で選んだ買う馬」なら True（1レースに1頭まで）。
COLUMNS = ("race_id", "horse_no", "rank", "odds", "p", "own")


@dataclass(frozen=True)
class RaceKind:
    name: str               # 固い・高配当狙い・混戦
    top: int                # ◎ の馬番
    chance: float           # 勝つ確率1位の馬の確率
    outsiders: float        # 4番人気以下の馬の、勝つ確率の合計
    value: float            # ◎ の期待値（勝つ確率 × 単勝オッズ。全頭の表の画像の「単勝の期待値」と同じ値）

    def text(self) -> str:
        """通知の1行。例「混戦（予想の勝つ見込み: 1位の馬 27%・4番人気以下の合計 41%）→ ◎ は期待値で選んだ馬（7番）」。

        同じ通知の「荒れやすさ」（roughness.py）は、オッズだけから見た 4番人気以下が勝つ見込みで、こちらは予想（市場と独自を合わせたもの）の確率。別の数字なので、言い方を分ける。
        ◎ の期待値の数字は文に入れない。買うかどうかの線に使う期待値は、対象ごとの決めた方式が別の（控えめな）確率で出すので、同じ文に2つの「期待値」が並ぶと食い違って見える。
        """
        way = WAYS[self.name] if self.name == FIRM else f"{WAYS[self.name]}（{self.top}番）"
        return f"{self.name}（予想の勝つ見込み: 1位の馬 {self.chance:.0%}・{HOLE_RANK}番人気以下の合計 {self.outsiders:.0%}）→ ◎ は{way}"


def top_chance(chance: pd.Series, race: pd.Series) -> pd.Series:
    """レースごとの、勝つ確率1位の馬の確率（レースの中で足して 1 にそろえたもの。race_id が索引）。確率の欠けた馬のいるレースは空（NaN）。"""
    total = chance.groupby(race).transform(lambda part: part.sum(min_count=len(part)))
    return (chance / total).groupby(race).max()


def firm(chance: pd.Series) -> bool | None:
    """1レースが固い型か（``chance`` は走る馬の勝つ確率）。確率の欠けた馬がいて決められなければ None。"""
    top = top_chance(chance.astype(float).reset_index(drop=True), pd.Series("", index=range(len(chance))))
    return None if top.empty or top.isna().iloc[0] else bool(top.iloc[0] >= FIRM_LINE)


def first(rows: pd.DataFrame, by: str) -> pd.Series:
    """レースごとに、``by`` の値がいちばん高い馬の馬番（同じ値なら、勝つ確率の高い馬、人気の上の馬、馬番の小さい馬）。"""
    ordered = rows.sort_values(["race_id", by, "p", "rank", "horse_no"], ascending=[True, False, False, True, True], kind="stable")
    return ordered.drop_duplicates("race_id").set_index("race_id")["horse_no"]


def judged(horses: pd.DataFrame, firm: float = FIRM_LINE, big: float = BIG_LINE) -> pd.DataFrame:
    """レースごとの型と ◎（race_id が索引。列は name・top・chance・outsiders・value）。

    ``horses`` は ``COLUMNS`` の列を持つ、走る馬の表（何レース分でもよい）。どの馬にも rank・odds・p が要る。勝つ確率は、レースの中で足して 1 にそろえてから使う。
    """
    table = horses[list(COLUMNS)].reset_index(drop=True)
    table = table.assign(p=table["p"] / table.groupby("race_id")["p"].transform("sum"))
    table = table.assign(value=table["p"] * table["odds"], hole=table["rank"] >= HOLE_RANK, near=table["p"] >= NEAR * table.groupby("race_id")["p"].transform("max"))
    races = pd.DataFrame({"chance": table.groupby("race_id")["p"].max(), "outsiders": table["p"].where(table["hole"], 0.0).groupby(table["race_id"]).sum()})
    races["likeliest"], races["valued"] = first(table, "p"), first(table[table["near"]], "value")
    races["hole"] = first(table[table["near"] & table["hole"]], "value")           # 勝てそうな穴馬がいないレースは欠損
    own = table[table["own"].astype(bool)].drop_duplicates("race_id").set_index("race_id")
    races["own"] = own["horse_no"]
    own_hole = races.index.isin(own.index[own["hole"]])
    names = np.select([races["chance"] >= firm, (races["outsiders"] >= big) & races["hole"].notna()], [FIRM, BIG], EVEN)
    top = np.select([names == FIRM, (names == BIG) & own_hole, names == BIG, races["own"].notna()],
                    [races["likeliest"], races["own"], races["hole"], races["own"]], races["valued"])
    races = races.assign(name=names, top=top.astype(int))
    values = table.set_index(["race_id", "horse_no"])["value"]
    races["value"] = values.reindex(pd.MultiIndex.from_arrays([races.index, races["top"]])).to_numpy()
    return races[["name", "top", "chance", "outsiders", "value"]]


def of(horses: pd.DataFrame, own: int | None) -> RaceKind | None:
    """1レースの型。``horses`` は horse_no・rank・odds・p_win の列を持つ、走る馬の表。``own`` は、決めた方式が期待値で選んだ買う馬の馬番（無ければ None）。

    人気・オッズ・勝つ確率のどれかが無い馬がいれば、型は決めない（None）。
    """
    if horses.empty or horses[["rank", "odds", "p_win"]].isna().any().any():
        return None
    number = horses["horse_no"].astype(int)
    table = pd.DataFrame({"race_id": "", "horse_no": number.to_numpy(), "rank": horses["rank"].to_numpy(float), "odds": horses["odds"].to_numpy(float),
                          "p": horses["p_win"].to_numpy(float), "own": (number == own).to_numpy() if own is not None else False})
    row = judged(table).iloc[0]
    return RaceKind(str(row["name"]), int(row["top"]), float(row["chance"]), float(row["outsiders"]), float(row["value"]))
