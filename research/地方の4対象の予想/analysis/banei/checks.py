"""これからの記録で見る確かめ。もう見た3期間（作る・選ぶ・最後）から決めた。これからの結果を見て、足したり変えたりしない。

過去の3期間（n31_analysis.py）と、これからのレース（n32_later.py）を、同じ数え方で並べる。1〜6 は 2026-12-28 に決めた。

1. 当たりの数 ÷ 締め切りの市場の見込み … 予想の力が残っているか（1 なら、市場のとおりにしか当たっていない）
2. 当たりの数 ÷ 予想の見込み … 確率の見込みが強気すぎないか（1 より小さいほど強気すぎ）
3. 期待値 1.0 以上の全部の組の回収率 … 買わなかった組も入れるので、数が多く、運に左右されにくい
4〜6. レースの条件ごとの、残りのレースとの回収率の差 … もう見た3期間では、3つとも同じ向きだった。ただし偶然でも出る大きさなので、本当の違いかは、これからの記録だけで決める
7. 3 の組のうち、7番人気以下の馬を含む組と含まない組の、回収率の差 … もう見た3期間では、どれも含む組のほうが高かった。2026-12-29 に足したので、もう結果を見ていた 12月28日のレースは数えない
"""

from __future__ import annotations

import pandas as pd

import runs  # noqa: F401
import outsiders
import slices

ODDS, TOP = "1番人気のオッズ", "◎の人気"
HITS, MODEL, WIDE = "当たりの数 ÷ 締め切りの市場の見込み", "当たりの数 ÷ 予想の見込み", "期待値1.0以上の全部の組の回収率"
FAR, SEEN_DAY = "期待値1.0以上の全部の組のうち、7番人気以下の馬を含む組", "20261228"
#: 名前 → （見る列, 区分, もう見た3期間の向き）。
CONDITIONS = {
    "1番人気のオッズが2倍未満のレース": (ODDS, lambda values: values < 2.0, slices.BAD),
    "1番人気のオッズが3倍以上のレース": (ODDS, lambda values: values >= 3.0, slices.GOOD),
    "◎が7番人気以下のレース": (TOP, lambda values: values >= 7, slices.GOOD),
}
NAMES = (HITS, MODEL, WIDE, *CONDITIONS, FAR)


def rate(part: pd.DataFrame) -> float:
    return float(part["paid"].sum() / part["stake"].sum()) if part["stake"].sum() else float("nan")


def times(part: pd.DataFrame, column: str) -> tuple[int, float]:
    """（当たりの数, 見込みの何倍か）。見込みの分からない組は、呼ぶ前に外す。"""
    hits = int(part["hit"].sum())
    return hits, hits / part[column].sum() if len(part) else float("nan")


def values(bets: pd.DataFrame, some: pd.DataFrame) -> dict[str, tuple[int, float]]:
    """名前 → （数えたもの, 値）。``bets`` は買った組（closing.py の close の列が要る）、``some`` は全部の組（relation.whole に outsiders.marked を付けたもの）。条件の値は、その条件の回収率 − 残りの回収率。"""
    bought, wide = bets[bets["stake"] > 0], some[some["ev"] >= 1.0]
    out = {name: times(bought[bought[column].notna()], column) for name, column in ((HITS, "close"), (MODEL, "p"))} | {WIDE: (len(wide), float(wide["back"].mean()))}
    for name, (column, inside, _) in CONDITIONS.items():
        now = inside(bought[column])
        out[name] = (bought.loc[now, "race_id"].nunique(), rate(bought[now]) - rate(bought[~now]))
    fresh = wide[~wide["race_id"].str.startswith(SEEN_DAY)]
    far = fresh[outsiders.DEEPEST] >= outsiders.FROM
    return out | {FAR: (int(far.sum()), float(fresh.loc[far, "back"].mean() - fresh.loc[~far, "back"].mean()))}
