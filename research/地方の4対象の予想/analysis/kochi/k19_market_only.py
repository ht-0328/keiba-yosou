"""比べる相手「市場だけ」（券種の担当の pool_order の着順の確率）との比べ。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k19_market_only.py" 14 12

1. 1・2・3着の組の当たり具合: 本命の予想と、市場だけ（単勝の割合 → pool_order.order）の、当たった3連単の組の確率の対数の差。
2. 形だけの力: 軸の相手を予想で選ばず、2〜9番人気の全部の馬を順に ◎ に置いたときの平均（相手の並びも市場だけ）。予想で選ぶ分の上がりが分かる。
出力は kochi/19-市場だけとの比べ.md。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "pools"))

import here  # noqa: E402
import common  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pool_order  # noqa: E402
import quick  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402
from race_view import RaceView  # noqa: E402

BANDS = range(2, 10)


def market_view(view: RaceView) -> RaceView:
    """着順の確率を、市場だけ（単勝の割合と pool_order の指数）に置き換えた材料。"""
    return RaceView(view.race_id, view.numbers, view.frames, view.win, view.place_low, pool_order.order(view.share, view.numbers, here.TARGET), view.powers, view.sold, view.facts)


def log_chance(view: RaceView, hits: dict[str, tuple[int, ...]]) -> float:
    at = {int(number): index for index, number in enumerate(view.numbers)}
    combo = [at.get(number) for number in hits.get(view.race_id, ())]
    return float("nan") if len(combo) != 3 or None in combo else float(np.log(view.order[tuple(combo)]))


def main() -> None:
    text = ["# 「市場だけ」との比べ", "", "市場だけ = 買う時刻の単勝の割合を、券種の担当の pool_order.order で着順の確率にしたもの。成績は買う時刻のオッズのあるレースだけ。", ""]
    for k in map(int, sys.argv[1:]):
        lab = setup_race.Lab(k)
        live = set(lab.rows.loc[lab.rows["source"] == market.LIVE, "race_id"])
        views = [view for view in lab.views("本命") if view.race_id in live]
        plain = [market_view(view) for view in views]
        top = lab.book.payouts[(lab.book.payouts["ticket"] == "3連単") & (lab.book.payouts["a"] > 0)].drop_duplicates("race_id")
        hits = {race: (a, b, c) for race, a, b, c in top[["race_id", "a", "b", "c"]].itertuples(index=False)}
        gap = pd.Series([log_chance(a, hits) - log_chance(b, hits) for a, b in zip(views, plain)], index=[view.race_id for view in views]).dropna()
        period = lab.races["period"].reindex(gap.index)
        rows = [[part, len(found), f"{found.mean():+.4f}", f"{found.mean() / (found.std() / len(found) ** 0.5):+.1f}"] for part, found in gap.groupby(period)]
        text += [f"## 発走 {k} 分前", "", "当たった3連単の組の確率の対数の差（本命 − 市場だけ。1レースあたり）", "", common.table(["期間", "レース", "差", "差 ÷ 誤差"], rows), ""]
        rows = []
        for budget, plan in strategy.PLANS.items():
            mine = lab.run(views, lambda v: strategy.bets_of(v, plan)[0])
            each = [lab.run(plain, lambda v, at=band: strategy.bets_of(v, replace(plan, low=at, high=at))[0]) for band in BANDS]
            for part in ("作る", "選ぶ"):
                scores = [quick.score(table[table["period"] == part]) for table in each]
                found = quick.score(mine[mine["period"] == part])
                rows.append([f"{budget:,}円", part, common.pct(found["回収率"]), common.pct(np.mean([one["回収率"] for one in scores])), "・".join(common.pct(one["回収率"], 0) for one in scores), common.pct(found["上位5除く"]), common.pct(np.mean([one["上位5除く"] for one in scores]))])
        text += ["同じ形で、◎ を予想で選んだときと、2〜9番人気を順に全部置いたとき（市場だけ）", "",
                 common.table(["予算", "期間", "予想で選ぶ", "市場だけの平均", "2・3・4・5・6・7・8・9番人気を ◎ に置いたとき", "予想の、上位5件を除く", "市場だけの、上位5件を除く平均"], rows), ""]
    (here.OUT / "19-市場だけとの比べ.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
