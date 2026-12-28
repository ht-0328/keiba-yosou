"""選んだ形が、学び方の揺れ・線の小さな動き・近い形で保つかを確かめる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/kochi/k17_stability.py" 14 [<くり返し=10>]

- 学び方の揺れ: 学ぶレースを、レース単位で引き直して（同じ数・重なりあり）学び直す。足し算の予想には乱数が無いので、これを「種」の代わりにする。
- 縮め方: 2つのモデルの縮めを半分・2倍にする、片方だけにする。
- 線の動き: 人気の帯・相手の頭数・売れ方の指数。
出力は data/stability-K<K>.csv と kochi/17-安定の確かめ-K<K>.md。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import here  # noqa: E402
import common  # noqa: E402
import final_fit  # noqa: E402
import linear_model  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import quick  # noqa: E402
import race_view  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402
from strategy import PLANS  # noqa: E402

NAMES = linear_model.columns(linear_model.USED)


def drawn(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """レース単位の引き直し（重なったレースには別の番号を付ける）。"""
    races = rows["race_id"].unique()
    picked = pd.Series(np.random.default_rng(seed).choice(races, len(races))).value_counts()
    parts = [rows[rows["race_id"].isin(picked.index[picked > turn])].assign(race_id=lambda d, t=turn: d["race_id"] + f"_{t}") for turn in range(picked.max())]
    return pd.concat(parts, ignore_index=True)


def walked(data: final_fit.Data, k: int, seed: int | None = None, moved: float | None = final_fit.MOVED_RIDGE, own: float | None = final_fit.OWN_RIDGE) -> pd.DataFrame:
    """final_fit.walk と同じ作り（``seed`` があれば引き直して学ぶ。``None`` の縮めのモデルは使わない）。"""
    rows, finals, parts = data.applied[k], data.finals(k), []
    for start, end in zip(final_fit.STARTS[:-1], [*final_fit.STARTS[1:-1], "2099-01-01"]):
        past = finals[finals["race_date"] < start]
        if seed is None:
            prior = data.prior(start, NAMES)
        else:
            past = drawn(past, seed)
            prior = linear_model.LinearModel.fit(drawn(data.learn[data.learn["race_date"] < start], seed), NAMES, final_fit.PRIOR_RIDGE)
        blank = linear_model.LinearModel(NAMES, prior.scale, {stage: np.append(1.0, np.zeros(len(NAMES))) for stage in (1, 2)})
        models = [linear_model.LinearModel.fit(past, NAMES, ridge, start=begin) for ridge, begin in ((moved, prior), (own, blank)) if ridge]
        parts.append(final_fit.scores(models, rows[(rows["race_date"] >= start) & (rows["race_date"] < end)]))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    k, repeats = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10
    lab, data, rows = setup_race.Lab(k), final_fit.Data((k,)), []

    def count(kind: str, name: str, views, plans=PLANS) -> None:
        for budget, plan in plans.items():
            table = lab.run(views, lambda v: strategy.bets_of(v, plan)[0])
            rows.extend({"種類": kind, "名前": name, "予算": budget, "期間": part, **quick.score(found)} for part, found in [*table.groupby("part"), ("全部", table)])

    def stepped(kind: str, name: str, views, edges=strategy.GRADE_EDGES, small: int = 1000) -> None:
        """推奨度ごとの予算（決めた形）。``edges`` は推奨度の区切り、``small`` は C の予算。"""
        def bets(view):
            _, favorite, cheap, others = strategy.bets_of(view, PLANS[3000])
            low = strategy.hit_chance(view, cheap, favorite, others) < edges[0]
            return strategy.bets_of(view, PLANS[small if low else 3000])[0]
        table = lab.run(views, bets)
        rows.extend({"種類": kind, "名前": name, "予算": 0, "期間": part, **quick.score(found)} for part, found in [*table.groupby("part"), ("全部", table)])

    def views_of(scores: pd.DataFrame, powers=None):
        return race_view.views(lab.rows, scores, powers or lab.powers, lab.sold, setup_race.FACTS)

    chosen = setup_race.scores_of("本命", k, lab.rows)
    base_views = views_of(chosen)
    count("本命", "選んだ形", base_views)
    stepped("本命", "選んだ形", base_views)
    for low in (0.035, 0.04, 0.05, 0.055, 0.06):
        stepped("C の区切り", f"{low:g}", base_views, (low, 0.07))
    for small in (500, 2000):
        stepped("C の予算", f"{small}円", base_views, small=small)
    for low, high in ((2, 7), (2, 8), (2, 10), (3, 9), (3, 8), (2, 6)):
        count("人気の帯", f"{low}〜{high}番人気", base_views, {b: replace(p, low=low, high=high) for b, p in PLANS.items()})
    for partners in (4, 5, 7, 8):
        count("相手の頭数", f"{partners}頭", base_views, {b: replace(p, partners=partners) for b, p in PLANS.items()})
    for scale in (0.95, 1.05):
        count("売れ方の指数", f"{scale}倍", views_of(chosen, {year: {ticket: value * scale for ticket, value in found.items()} for year, found in lab.powers.items()}))
    for name, moved, own in (("移して直すだけ", final_fit.MOVED_RIDGE, None), ("ファイナルだけ", None, final_fit.OWN_RIDGE), ("縮めを半分", final_fit.MOVED_RIDGE / 2, final_fit.OWN_RIDGE / 2), ("縮めを2倍", final_fit.MOVED_RIDGE * 2, final_fit.OWN_RIDGE * 2)):
        now = views_of(walked(data, k, None, moved, own))
        count("縮め方", name, now)
        stepped("縮め方", name, now)
        print(name, flush=True)
    for seed in range(repeats):
        now = views_of(walked(data, k, seed))
        count("引き直して学ぶ", f"{seed + 1}回目", now)
        stepped("引き直して学ぶ", f"{seed + 1}回目", now)
        print("引き直し", seed + 1, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(here.DATA / f"stability-K{k}.csv", index=False, encoding="utf-8")
    lines = []
    for (kind, budget), found in out.groupby(["種類", "予算"], sort=False):
        table = found.pivot(index="名前", columns="期間", values="回収率")
        table5 = found.pivot(index="名前", columns="期間", values="上位5除く")
        lines.append([kind, f"{budget:,}円" if budget else "推奨度ごと", len(table), *[f"{common.pct(table[part].mean(), 0)}（{common.pct(table[part].min(), 0)}〜{common.pct(table[part].max(), 0)}）" for part in (*setup_race.PARTS, "全部")], common.pct(table5["全部"].mean(), 0)])
    text = [f"# 安定の確かめ（発走 {k} 分前）", "", "回収率の平均（いちばん低い値〜いちばん高い値）。「全部」は3つの部分を合わせた全レース（確定オッズの参考を含む）。", "", common.table(["動かしたもの", "予算", "形の数", *setup_race.PARTS, "全部", "全部の、上位5件を除いた平均"], lines), ""]
    (here.OUT / f"17-安定の確かめ-K{k}.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
