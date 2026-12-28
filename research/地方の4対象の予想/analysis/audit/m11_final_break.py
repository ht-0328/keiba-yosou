"""最後の期間の道すじだけにある混入を探す、こわす試験。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m11_final_break.py" 日 2026-07-12:4 2026-11-07:6 …   … 材料（日付:レース番号）
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m11_final_break.py" 月                             … 2段目の月ごとの学び直し
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m11_final_break.py" 四半期 <種>                    … 1段目の区切り

「日」は、前の監査（m02。レースの中での入れ替え）より強いこわし方をする。
- 切る: そのレースより後に発走したレース（同じ日は、発走の 30 分前より後）の行を全部消し、そのレース自身の着順・時計・オッズ・人気は雑音に替える。
- 雑音: 行は残し、後のレース全部の時計に 0.5〜2 倍を掛け、着順・オッズ・人気を入れ替える（レースごとの平均や、全体の中央値に頼る材料があれば、ここで分かる）。
変わらなかったら、その材料から1段目（学び直した種1）の点数も出し、保存分と比べる。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import broken  # noqa: E402
import features  # noqa: E402
import m02_break_day as day_break  # noqa: E402
import n04_ability  # noqa: E402
import numpy as np  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = ["place", "won", "log_share", "final_share"]
runs = replay.runs


def noisy(table: pd.DataFrame, where: np.ndarray) -> pd.DataFrame:
    """``where`` の行の結果を、レースの中で入れ替えたうえ、時計とオッズの大きさもレースごとに変える。"""
    ran = where & (table["abnormal"] == 0).to_numpy() & table["finish"].gt(0).to_numpy()
    out = broken.shuffled(table.rename(columns={"rid": "race_id"}), day_break.RESULTS, ran).rename(columns={"race_id": "rid"})
    rates = np.random.default_rng(1228).uniform(0.5, 2.0, (out["rid"].nunique(), 2))[pd.factorize(out["rid"])[0]]
    for at, name in enumerate(("time", "win_odds")):
        out[name] = np.where(ran, out[name].astype(float) * rates[:, at], out[name].astype(float))
    return out


def by_day(values: list[str]) -> None:
    table, now = runs.confirmed("最後"), pd.read_parquet(runs.DATA / "features-最後.parquet")
    _, names = n04_ability.load("最後")
    seen = pd.concat([runs.visible(name, 14) for name in ("作る＋選ぶ", "最後")])
    sold = pd.MultiIndex.from_frame(seen[["race_id", "horse_no"]].astype({"horse_no": int}))
    at = day_break.minutes(table["post"])
    for value in values:
        day, number = value.split(":")
        own = ((table["date"] == day) & (table["race_no"] == int(number))).to_numpy()
        later = ((table["date"] > day) | ((table["date"] == day) & (at > at[own].iloc[0] - features.SEEN_AFTER))).to_numpy()
        for title, some in (("切る", noisy(table, own)[~later | own].reset_index(drop=True)), ("雑音", noisy(table, later))):
            present = pd.Series(pd.MultiIndex.from_frame(some[["rid", "umaban"]].astype({"umaban": int})).isin(sold), index=some.index)
            then, _ = features.build(some, present)
            race = set(now.loc[(now["date"] == day) & (now["race_no"] == int(number)), "race_id"])
            count, found = day_break.gaps(then, now, race, names)
            after = "" if title == "切る" else f"・後の日のレースで変わった材料 {len(day_break.gaps(then, now, set(now.loc[now['date'] > day, 'race_id']), names)[1])} 個"
            print(f"{day} {number}R {title}: {count} 頭・材料 {len(names)} 個・違い {found or 'なし'}{after}", flush=True)


def by_month() -> None:
    table, book = replay.n06_stage2.deck(replay.MINUTES, replay.SEEDS, "最後"), replay.money.Book.read()
    kept = pd.read_parquet(replay.base.DATA / f"bets-{replay.base.BANEI}-最後-K{replay.MINUTES}.parquet")
    months = table["date"].dt.strftime("%Y-%m")
    for month in sorted(months[months >= "2026-04"].unique()):
        spoiled = broken.shuffled(table, RESULTS, (months >= month).to_numpy() & (table["abnormal"] == 0).to_numpy())
        horses, combos = replay.month_tables(spoiled, month, replay.MINUTES, "最後")
        made = replay.decision.bet_table(replay.backtest.decisions("最後", horses, combos, book)[0])
        mine = kept[kept["race_id"].str[:6] == month.replace("-", "")]
        print(f"{month}: 保存 {mine['race_id'].nunique()} レース・違うレース {len(broken.different(made, mine))}", flush=True)


def by_quarter(seed: int) -> None:
    table, names = n04_ability.load("最後")
    kept = pd.read_parquet(runs.DATA / f"ability-{seed}-最後.parquet")
    for first, end in n04_ability.folds("最後"):
        models = n04_ability.fit_all(table[table["date"] < first].copy(), names, seed, n04_ability.TREES)
        test = table[(table["date"] >= first) & (table["date"] < end)]
        both = test[["race_id", "horse_no"]].assign(**{kind: model.predict(test[names]) for kind, model in models.items()}).merge(kept, on=["race_id", "horse_no"], suffixes=("", "_kept"))
        print(f"種 {seed}・{first}〜{end}: {len(both):,}/{len(test):,} 頭・違いの最大 {max(float((both[kind] - both[f'{kind}_kept']).abs().max()) for kind in models)}", flush=True)


def main() -> None:
    opened.confirm(replay.base.BANEI)
    {"日": lambda: by_day(sys.argv[2:]), "月": by_month, "四半期": lambda: by_quarter(int(sys.argv[2]))}[sys.argv[1]]()


if __name__ == "__main__":
    main()
