"""◎ の選び方の比べ。対象ごとの「馬の表」（決まった列）から、選び方ごとに ◎ を1頭ずつ選んで、成績を数える。

馬の表は、対象ごとの部品（top_pick_<対象>.py）が、保存済みの研究の表から作る（研究の表は作り直さない）。列は ``COLUMNS``:

- race_id・race_date（YYYY-MM-DD）・period（作る・選ぶ・最後）・horse_no
- odds … 買う時刻（発走 14 分前の発表）の単勝オッズ。人気はこの順（同じオッズは馬番の小さい方が上）
- p_market … 市場の勝つ確率（買う時刻の単勝オッズから）
- p_own … オッズを使わない独自の能力の予想の、勝つ確率
- p_mix … 市場と独自を合わせた予想（その対象の決めた方式が使う確率）の、勝つ確率
- finish … 確定の着順（着の無い馬は欠損）
- win_pay・place_pay … その馬の単勝・複勝を 100 円買ったときの払戻（外れは 0。その券種の発売が無いレースは欠損で、回収率と差はそのレースを数えない）
- live_mark … 決めた方式（いまの通知）の印（無ければ空）

走らなかった馬（取消・除外）は表に入れない。数えるのは、走る馬の全部に odds・p_market・p_own・p_mix があり、勝ち馬のいるレースだけ（どの選び方も同じレースで比べる）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ("race_id", "race_date", "period", "horse_no", "odds", "p_market", "p_own", "p_mix", "finish", "win_pay", "place_pay", "live_mark")
#: 比べる相手（オッズの順だけで選ぶ）と、いまの通知の ◎。
FAVORITE, SECOND, LIVE = "単純に1番人気", "単純に2番人気", "いまの通知の◎"
#: 確率で選ぶ4通り。（名前, 使う確率の列, 1番人気を外すか）
WAYS = (("独自能力だけ・1番人気を含む", "p_own", False), ("独自能力だけ・1番人気を除く", "p_own", True),
        ("市場＋独自・1番人気を含む", "p_mix", False), ("市場＋独自・1番人気を除く", "p_mix", True))
ORDER = (FAVORITE, SECOND, LIVE, *(name for name, _, _ in WAYS))
TOP_MARK = "◎"
#: 「高い払戻に頼っていないか」を見るときに除く件数。
TOP_HITS = 5
ALL = "合計"


def ranked(horses: pd.DataFrame) -> pd.DataFrame:
    """買う時刻の人気（pop）を足す。"""
    ordered = horses.sort_values(["race_id", "odds", "horse_no"], kind="stable")
    return ordered.assign(pop=ordered.groupby("race_id").cumcount() + 1).reset_index(drop=True)


def usable(horses: pd.DataFrame) -> pd.DataFrame:
    """比べに使えるレースだけ（走る馬の全部に odds・p_market・p_own・p_mix があり、勝ち馬がいる）。"""
    filled = horses[["odds", "p_market", "p_own", "p_mix"]].notna().all(axis=1)
    whole = filled.groupby(horses["race_id"]).transform("all")
    winner = (horses["finish"] == 1).groupby(horses["race_id"]).transform("any")
    return horses[whole & winner].reset_index(drop=True)


def best(horses: pd.DataFrame, column: str) -> pd.DataFrame:
    """レースごとに、その確率がいちばん高い馬（同じ値なら人気の上の馬）。"""
    return horses.sort_values(["race_id", column, "pop"], ascending=[True, False, True], kind="stable").drop_duplicates("race_id")


def picks(horses: pd.DataFrame) -> pd.DataFrame:
    """選び方ごとの ◎（1レース1頭）。``horses`` は ``ranked`` と ``usable`` を通したもの。列 way が選び方。"""
    found = [horses[horses["pop"] == 1].assign(way=FAVORITE), horses[horses["pop"] == 2].assign(way=SECOND)]
    live = horses[horses["live_mark"] == TOP_MARK]
    if len(live):
        found.append(live.drop_duplicates("race_id").assign(way=LIVE))
    for name, column, without_favorite in WAYS:
        pool = horses[horses["pop"] != 1] if without_favorite else horses
        found.append(best(pool, column).assign(way=name))
    return pd.concat(found, ignore_index=True)


def score(rows: pd.DataFrame) -> dict[str, float]:
    """◎ の成績（``rows`` は1レース1頭）。回収率は 100 円ずつ買ったとき。"""
    if rows.empty:
        return {"レース": 0}
    win = rows["win_pay"].to_numpy(float)
    return {"レース": len(rows), "勝率": float((rows["finish"] == 1).mean()), "連対率": float((rows["finish"] <= 2).mean()), "複勝率": float((rows["finish"] <= 3).mean()),
            "単勝の回収率": float(win.mean() / 100), "複勝の回収率": float(rows["place_pay"].mean() / 100),
            "単勝の回収率（高い払戻の上位5件を除く）": float(np.sort(win)[:-TOP_HITS].sum() / (100 * len(win))) if len(win) > TOP_HITS else float("nan"),
            "平均人気": float(rows["pop"].mean()), "平均オッズ": float(rows["odds"].mean()), "1番人気の割合": float((rows["pop"] == 1).mean())}


def summary(picked: pd.DataFrame) -> pd.DataFrame:
    """選び方 × 期間（と合計）の成績。"""
    out = []
    for way in [name for name in ORDER if name in set(picked["way"])]:
        mine = picked[picked["way"] == way]
        for period, rows in [*mine.groupby("period", sort=False), (ALL, mine)]:
            out.append({"選び方": way, "期間": period, **score(rows)})
    return pd.DataFrame(out)


def split(picked: pd.DataFrame) -> pd.DataFrame:
    """◎ が1番人気だったとき・1番人気でなかったときの成績（選び方 × 期間と合計）。"""
    out = []
    for way in [name for name in ORDER if name in set(picked["way"]) and name not in (FAVORITE, SECOND)]:
        mine = picked[picked["way"] == way]
        for period, rows in [*mine.groupby("period", sort=False), (ALL, mine)]:
            for label, part in (("1番人気のとき", rows[rows["pop"] == 1]), ("1番人気でないとき", rows[rows["pop"] != 1])):
                out.append({"選び方": way, "期間": period, "◎": label, **score(part)})
    return pd.DataFrame(out)


def against(picked: pd.DataFrame, base: str = FAVORITE) -> pd.DataFrame:
    """同じレースで、``base``（単純に1番人気など）と比べた差と、その標準誤差（レースごとの差から）。差は 選び方 − base。"""
    out = []
    reference = picked[picked["way"] == base].set_index("race_id")
    for way in [name for name in ORDER if name in set(picked["way"]) and name != base]:
        mine = picked[picked["way"] == way].set_index("race_id")
        both = mine.join(reference[["finish", "win_pay", "place_pay"]], rsuffix="_base", how="inner")
        for period, rows in [*both.groupby("period", sort=False), (ALL, both)]:
            row = {"選び方": way, "期間": period, "レース": len(rows), "同じ馬を選んだ割合": float((rows["pop"] == reference.loc[rows.index, "pop"]).mean())}
            pairs = {"勝率の差": ((rows["finish"] == 1).astype(float), (rows["finish_base"] == 1).astype(float)),
                     "複勝率の差": ((rows["finish"] <= 3).astype(float), (rows["finish_base"] <= 3).astype(float)),
                     "単勝の回収率の差": (rows["win_pay"] / 100, rows["win_pay_base"] / 100), "複勝の回収率の差": (rows["place_pay"] / 100, rows["place_pay_base"] / 100)}
            for name, (left, right) in pairs.items():
                gap = (left - right).to_numpy(float)
                gap = gap[~np.isnan(gap)]          # 複勝の発売が無いレース（払戻が欠損）は、その券種の差からだけ外す
                row[name], row[f"{name}の標準誤差"] = float(gap.mean()), float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else float("nan")
            out.append(row)
    return pd.DataFrame(out)


def likelihood(horses: pd.DataFrame) -> pd.DataFrame:
    """勝ち馬に付けていた確率の対数の平均（レースの中で足して 1 にしてから）。大きいほど、勝ち馬を言い当てている。市場との差と標準誤差も出す。"""
    table = horses.copy()
    for column in ("p_market", "p_own", "p_mix"):
        table[column] = table[column].clip(lower=1e-6) / table[column].clip(lower=1e-6).groupby(table["race_id"]).transform("sum")
    winners = table[table["finish"] == 1].drop_duplicates("race_id")
    out = []
    for period, rows in [*winners.groupby("period", sort=False), (ALL, winners)]:
        market = np.log(rows["p_market"].to_numpy(float))
        for name, column in (("市場だけ", "p_market"), ("独自能力だけ", "p_own"), ("市場＋独自", "p_mix")):
            gap = np.log(rows[column].to_numpy(float)) - market
            out.append({"予想": name, "期間": period, "レース": len(rows), "勝ち馬の確率の対数の平均": float(np.log(rows[column].to_numpy(float)).mean()),
                        "市場との差": float(gap.mean()), "差の標準誤差": float(gap.std(ddof=1) / np.sqrt(len(gap))) if len(gap) > 1 else float("nan")})
    return pd.DataFrame(out)
