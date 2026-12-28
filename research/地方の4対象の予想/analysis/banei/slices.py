"""買った組を条件で切り分け、3期間（作る・選ぶ・最後）で同じ向きかを見る部品。

- 向き: その区分の回収率が、同じ期間の残りの組より高いか低いか。3期間とも高ければ「3期間とも良い」。
- 切り分けをたくさん見れば、偶然だけでも「3期間とも良い」区分が出る。偶然で出る大きさかは chance.py で見る。
- 区分の境目は、成績を見る前に決めた（どの期間にもレースが残る、切りの良い値）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import runs  # noqa: F401
import settle

PERIODS = ("作る", "選ぶ", "最後")
FEW = 20                              # どれかの期間で、買ったレース（組の条件では点）がこれより少ない区分は、向きを言わない
GOOD, BAD, ONLY_LAST, MIXED, SHORT = "3期間とも良い", "3期間とも悪い", "最後だけ良い", "まちまち", "数が足りない"


@dataclass(frozen=True)
class Cut:
    """1つの条件の切り分け方。"""

    names: list[str]                                        # 区分の並び
    label: Callable[[pd.DataFrame], pd.Series]              # 買った組の表 → 区分の名前


def bands(column: str, edges: list[float], names: list[str]) -> Cut:
    """数の列を境目で分ける（境目の値は、上の区分に入る）。"""
    return Cut(names, lambda table: pd.cut(table[column], [-np.inf, *edges, np.inf], right=False, labels=names).astype(str))


def renamed(column: str, names: dict) -> Cut:
    return Cut(list(dict.fromkeys(names.values())), lambda table: table[column].map(names))


def same(column: str, names: list[str]) -> Cut:
    return Cut(names, lambda table: table[column])


HIGH, SPECIAL = "A級・オープン・重賞", "特別・準重賞・重賞"
CLASS_GROUPS = {"2歳": "2歳・3歳", "3歳": "2歳・3歳", "C2": "C級", "C1": "C級", "B4": "B4・B3", "B3": "B4・B3", "B2": "B2・B1", "B1": "B2・B1", "A2": HIGH, "A1": HIGH, "オープン": HIGH, "重賞": HIGH}
SEASONS = {**{f"{month:02d}": "春（3〜5月）" for month in (3, 4, 5)}, **{f"{month:02d}": "夏（6〜8月）" for month in (6, 7, 8)}, **{f"{month:02d}": "秋（9〜11月）" for month in (9, 10, 11)}, **{f"{month:02d}": "冬（12〜2月）" for month in (12, 1, 2)}}

#: レースの条件（同じレースの組は、どれも同じ区分になる）。
RACE: dict[str, Cut] = {
    "クラス": renamed("クラス", CLASS_GROUPS),
    "重賞・特別か": renamed("格", {"一般": "一般", "特別": SPECIAL, "準重賞": SPECIAL, "重賞": SPECIAL}),
    "馬場水分": bands("水分", [1.5, 2.0, 2.5], ["1.5%未満", "1.5〜1.9%", "2.0〜2.4%", "2.5%以上"]),
    "頭数": bands("頭数", [9, 10], ["8頭以下", "9頭", "10頭"]),
    "負担重量の差": bands("荷の差", [20, 30], ["20kg未満", "20〜29kg", "30kg以上"]),
    "負担重量の平均": bands("荷の平均", [560, 640], ["560kg未満", "560〜639kg", "640kg以上"]),
    "季節": Cut(list(dict.fromkeys(SEASONS.values())), lambda table: table["date"].str[5:7].map(SEASONS)),
    "曜日": renamed("曜日", {5: "土曜", 6: "日曜", **{day: "平日" for day in range(5)}}),
    "レース番号": bands("race_no", [5, 9], ["1〜4R", "5〜8R", "9R以降"]),
    "オッズの断面の古さ": bands("断面の古さ", [2], ["0〜1分", "2分以上"]),
    "1番人気のオッズ": bands("1番人気のオッズ", [2.0, 3.0], ["2倍未満", "2倍台", "3倍以上"]),
    "1番人気の扱い": same("1番人気の扱い", ["買い目に入れた", "買い目に入れない", "消にした"]),
    "◎の人気": bands("◎の人気", [2, 4, 7], ["1番人気", "2〜3番人気", "4〜6番人気", "7番人気以下"]),
    "推奨度": same("confidence", ["A", "B", "C"]),
    "1レースの点数": bands("点数", [2, 3], ["1点", "2点", "3点以上"]),
    "単勝を買うか": Cut(["単勝を買う", "単勝を買わない"], lambda table: table["券種の組"].str.contains("単勝").map({True: "単勝を買う", False: "単勝を買わない"})),
}
#: 組の条件（同じレースの中でも、組ごとに区分が変わる）。
BET: dict[str, Cut] = {
    "券種": same("ticket", ["単勝", "馬連", "3連複"]),
    "払戻の見込み": bands("odds", [5, 10, 20, 50], ["5倍未満", "5倍以上10倍未満", "10倍以上20倍未満", "20倍以上50倍未満", "50倍以上"]),
    "軸の馬の人気": bands("rank", [2, 4, 7], ["1番人気", "2〜3番人気", "4〜6番人気", "7番人気以下"]),
    "組の中のいちばん人気の無い馬": bands("いちばん下の人気", [4, 7], ["3番人気まで", "4〜6番人気", "7番人気以下"]),
    "当たる確率の見込み": bands("p", [0.05, 0.10, 0.20], ["5%未満", "5%以上10%未満", "10%以上20%未満", "20%以上"]),
    "期待値が線を超えた分": bands("余り", [1.10, 1.25], ["線の1.1倍未満", "線の1.1〜1.25倍", "線の1.25倍以上"]),
}


def rate(paid: np.ndarray, stake: np.ndarray) -> np.ndarray:
    return np.divide(paid, stake, out=np.full(np.shape(paid), np.nan), where=np.asarray(stake) > 0)


def interval(part: pd.DataFrame, rounds: int = 2000) -> tuple[float, float]:
    """回収率の 95% の幅（買った日を引き直す）。"""
    return settle.interval(part.groupby("date")[["stake", "paid"]].sum(), rounds)


def row_of(part: pd.DataFrame) -> dict[str, float]:
    """1つの切り分けの成績。"""
    races = part.groupby("race_id")["paid"].sum()
    stake, paid = float(part["stake"].sum()), float(part["paid"].sum())
    return {"レース": len(races), "点": len(part), "的中率": float((races > 0).mean()) if len(races) else np.nan, "回収率": paid / stake if stake else np.nan, "利益": paid - stake, "上位5件を除く": settle.without_top(part, 5) if stake else np.nan}


def direction(rates: list[float], rests: list[float], counts: list[int]) -> str:
    """3期間の（区分の回収率, 残りの回収率）から、向きの名前。"""
    if min(counts) < FEW:
        return SHORT
    better = [one > other for one, other in zip(rates, rests)]
    return GOOD if all(better) else BAD if not any(better) else ONLY_LAST if better == [False, False, True] else MIXED


def table_of(bets: pd.DataFrame, name: str, cut: Cut, wide: bool = False) -> pd.DataFrame:
    """1つの条件の、区分ごとの成績（期間ごとと、3期間をまとめたもの）と向き。``wide`` は組の条件（数を点で数える）。"""
    some = bets[bets["stake"] > 0]
    label, rows = cut.label(some), []
    if set(label.dropna()) - set(cut.names) or label.isna().any():
        raise ValueError(f"{name}: 区分の名前が付かない組があります")
    for value in [one for one in cut.names if (label == one).any()]:
        row: dict[str, object] = {"条件": name, "区分": value}
        rates, rests, counts = [], [], []
        for period in PERIODS:
            now = some["期間"] == period
            found, rest = row_of(some[now & (label == value)]), some[now & (label != value)]
            row |= {f"{key} {period}": number for key, number in found.items()}
            rates.append(found["回収率"])
            rests.append(float(rate(rest["paid"].sum(), rest["stake"].sum())))
            counts.append(found["点" if wide else "レース"])
        whole = some[label == value]
        low, high = interval(whole)
        rows.append(row | {f"{key} 3期間": number for key, number in row_of(whole).items()} | {"幅の下": low, "幅の上": high, "いちばん悪い期間": np.nanmin(rates), "向き": direction(rates, rests, counts)})
    return pd.DataFrame(rows)
