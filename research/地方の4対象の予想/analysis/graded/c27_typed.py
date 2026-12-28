"""型を入れた着順の確率（g_typed.py）が、単勝の売れ方だけの確率より良いかを、対数尤度で確かめる。良ければ、その確率で点数の比べもやり直す。

    python c27_typed.py 14
    python c27_typed.py 12

年ごとに、その年より前のレースだけで学ぶ（前の期間には、2019 年までの条件交流などだけで学んだものを当てる）。決めごとは docs/交流重賞の重点改善-先に決めたこと.md の 5。
出力は graded/26-型を入れた確率-<時刻>分前.md と data/typed-board-<時刻>.parquet・data/typed-points-<時刻>.csv。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import c24_points
import g_common as g
import g_points as points
import g_typed as typed
import tickets
from c08_board import params_for, sold_map
from c22_boards import KEYS, PERIODS, Seen
from c26_exchange_check import rows as exchange_rows
from g_common import common

FIRST_YEAR, LAST_PARAMS = 2020, 2026          # 決めた方式の係数があるのは 2026 年まで。先の年は、並行記録の側で初めて作られる（ここで先に作ると、決めた方式の置き場にファイルが増える）
STAGES = ("1着", "2着", "3着")


def other_races() -> pd.DataFrame:
    """学びに足す、対象の外の、中央の馬が出たレース（条件交流・準重賞・特別）。"""
    return exchange_rows(fewest=1).rename(columns={"rank": "pop", "side": "side_rank", "venue_code": "venue", "race_date": "date", "distance_m": "distance"})


def graded_rows(seen: Seen) -> pd.DataFrame:
    """交流重賞の馬（買う時刻の単勝。学ぶときは確定の単勝を使うので、別に final を持つ）。"""
    return seen.horses.merge(seen.races[["race_id", "date", "venue", "distance"]], on="race_id")


def final_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """学ぶ側の行: 確定の単勝で、見込みと人気の順を付け直す。"""
    out = rows[rows["final_win"] > 0].copy()
    share = 1 / out["final_win"]
    out["m"] = share / share.groupby(out["race_id"]).transform("sum")
    out["pop"] = out.groupby("race_id")["m"].rank(ascending=False, method="first").astype(int)
    out["side_rank"] = out.groupby(["race_id", "is_jra"])["m"].rank(ascending=False, method="first").astype(int)
    return out


def models(graded: pd.DataFrame, last: int = 2026) -> dict[str, typed.Typed]:
    """当てる年 → 学んだもの（``last`` 年まで）。「前」は、2019 年までの、対象の外のレースだけ。"""
    others, past = other_races(), final_rows(graded)
    names = ["race_id", "date", "m", "finish", "is_jra", "side_rank", "pop", "distance", "venue"]
    found = {"前": typed.fit(others.loc[others["date"] < f"{FIRST_YEAR}-01-01", names], tuple(params_for(FIRST_YEAR)["powers"]))}
    for year in range(FIRST_YEAR, last + 1):
        both = pd.concat([others.loc[others["date"] < f"{year}-01-01", names], past.loc[past["date"] < f"{year}-01-01", names]], ignore_index=True)
        found[str(year)] = typed.fit(both, tuple(params_for(min(year, LAST_PARAMS))["powers"]))
    return found


def likelihood(part: pd.DataFrame, model: typed.Typed, plain: typed.Typed) -> list[float]:
    """1レースの、段ごとの対数尤度の差（型あり − なし）。同着・欠けの段は NaN。"""
    finish = part["finish"].to_numpy()
    out, left = [], np.ones(len(part), dtype=bool)
    for stage, (mine, base_line) in enumerate(zip(model.weights(part), plain.weights(part)), 1):
        at = np.flatnonzero(finish == stage)
        if len(at) != 1:
            return out + [np.nan] * (len(STAGES) - len(out))
        out.append(float(np.log(mine[at[0]] / mine[left].sum()) - np.log(base_line[at[0]] / base_line[left].sum())))
        left[at] = False
    return out


def boards(graded: pd.DataFrame, found: dict[str, typed.Typed]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（レースごとの対数尤度の差, 組ごとの型を入れた確率 p2）。"""
    sold, gains, parts = sold_map(), [], []
    zero = np.zeros(len(typed.NAMES))
    for race, part in graded.groupby("race_id", sort=False):
        period, year = part["period"].iloc[0], race[:4]
        model = found["前" if period == "前" else year]
        gains.append((race, period, *likelihood(part, model, typed.Typed(model.powers, (zero, zero, zero)))))
        parts.append(tickets.probabilities(model.order(part), part["horse_no"].to_numpy(int), part["frame"].to_numpy(int), sold[race]).assign(race_id=race))
    return pd.DataFrame(gains, columns=["race_id", "period", *STAGES]), pd.concat(parts, ignore_index=True).rename(columns={"p": "p2"})


def gain_rows(gains: pd.DataFrame) -> list[list[object]]:
    rows = []
    for period in PERIODS:
        part = gains[gains["period"] == period]
        cells = []
        for stage in STAGES:
            value = part[stage].dropna()
            cells.append(f"{value.mean() * 1000:+.1f}（{value.mean() / (value.std() / np.sqrt(len(value))):+.1f}）")
        rows.append([period, len(part), *cells])
    return rows


def passed(gains: pd.DataFrame) -> bool:
    """先に決めた条件: 3つの段の合計が、作るで良くなり、選ぶ・最後でも悪くならない。"""
    total = gains.assign(total=gains[list(STAGES)].sum(axis=1)).groupby("period")["total"].mean()
    return bool(total["作る"] > 0 and total["選ぶ"] >= 0 and total["最後"] >= 0)


def main() -> None:
    common.lower_priority()
    moment = sys.argv[1]
    seen = Seen.read(moment)
    graded = graded_rows(seen)
    found = models(graded)
    gains, table = boards(graded, found)
    good = passed(gains)
    total = gains.assign(total=gains[list(STAGES)].sum(axis=1)).groupby("period")["total"].mean()
    beta = [[name, *[f"{np.exp(found['2026'].betas[stage][at]):.2f}" for stage in range(3)]] for at, name in enumerate(typed.NAMES)]
    lines = [f"# 型を入れた着順の確率（発走 {moment} 分前）", "", f"- 学んだレース: 対象の外の、中央の馬が出たレース {other_races()['race_id'].nunique():,} と、その年より前の交流重賞。", "",
             "## 当たりやすさの良し悪し（対数尤度の差。1000 倍。プラスなら型を入れたほうが良い。かっこは標準誤差の何倍か）", "", common.table(["期間", "レース", *STAGES], gain_rows(gains)), "",
             f"- 3つの段の合計: {' ／ '.join(f'{period} {total[period] * 1000:+.1f}' for period in PERIODS)}。先に決めた条件（作るで良くなり、選ぶ・最後で悪くならない）に**{'合う' if good else '合わない'}**。", "",
             "## 足し算の中身（2026 年に使うもの。何倍か。基準は中央の1番手）", "", common.table(["材料", *STAGES], beta), ""]
    board = seen.board.merge(table, on=KEYS, how="left").rename(columns={"p": "p_market", "p2": "p"})
    board.to_parquet(g.DATA / f"typed-board-{moment}.parquet", index=False)
    if good:
        now = points.current(seen, moment)
        fresh = Seen(seen.races, seen.horses, board)
        shapes = c24_points.tried(points.marked(fresh), fresh, now)
        shapes.to_csv(g.DATA / f"typed-points-{moment}.csv", index=False, encoding="utf-8-sig")
        lines += ["## この確率での点数の比べ", "", *c24_points.page(shapes, points.periods(now, seen, now), moment)[2:]]
    g.write(g.OUT / f"26-型を入れた確率-{moment}分前.md", lines)
    print("\n".join(lines[:100]))


if __name__ == "__main__":
    main()
