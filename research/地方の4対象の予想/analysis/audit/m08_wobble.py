"""報告「ばんえいの監査」の残りの数: 最後の評価と同じ四半期ごとの学び直しで数え直したとき、時期ごと、最後の期間と同じレース数での揺れ。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m08_wobble.py" 学ぶ      … 保存分に無い区切り（4月・10月の初日）の1段目を学ぶ
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m08_wobble.py" 数える
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import n04_ability  # noqa: E402
import n06_stage2  # noqa: E402
import numpy as np  # noqa: E402
import odds  # noqa: E402
import pandas as pd  # noqa: E402
import pipeline  # noqa: E402

base, money = replay.base, replay.money
OUT = base.REPORTS / "audit" / "data"
EXTRA = [("2024-04-01", "2024-07-01"), ("2024-10-01", "2025-01-01"), ("2025-04-01", "2025-07-01"), ("2025-10-01", "2026-01-01")]
SPANS = {"作る": ("20240101", "20250701"), "選ぶ": ("20250701", "20260401"), "2025-07〜09": ("20250701", "20251001"), "2025-10〜12": ("20251001", "20260101"), "2026-01〜03": ("20260101", "20260401"), "いちばん新しい6か月": ("20251001", "20260401")}
DRAWS, SEED = 5000, 1228


def learn() -> None:
    table, names = n04_ability.load()
    for seed in replay.SEEDS:
        parts = []
        for first, end in EXTRA:
            models = n04_ability.fit_all(table[table["date"] < first].copy(), names, seed, n04_ability.TREES)
            test = table[(table["date"] >= first) & (table["date"] < end)]
            parts.append(test[["race_id", "horse_no"]].assign(**{kind: model.predict(test[names]) for kind, model in models.items()}))
            print(seed, first, flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(OUT / f"ばんえい-四半期-{seed}.parquet", index=False)


def quarterly_scores(seeds: list[int], period: str) -> pd.DataFrame:
    """半年ごとの保存分のうち、4〜6月と10〜12月を、四半期ごとに学び直した点数に替えたもの。"""
    tables = []
    for seed in seeds:
        fresh = pd.read_parquet(OUT / f"ばんえい-四半期-{seed}.parquet")
        old = pd.read_parquet(replay.runs.DATA / f"ability-{seed}.parquet")
        tables += [fresh, old[~old["race_id"].isin(set(fresh["race_id"]))]]
    return pd.concat(tables).groupby(["race_id", "horse_no"], as_index=False)[list(replay.stage2.SCORES)].mean()


def per_race(bets: pd.DataFrame, book: money.Book) -> pd.DataFrame:
    return money.settle(bets, book).groupby("race_id").agg(stake=("stake", "sum"), paid=("paid", "sum"))


def show(title: str, races: pd.DataFrame) -> None:
    parts = {name: races[(races.index.str[:8] >= first) & (races.index.str[:8] < end)] for name, (first, end) in SPANS.items()}
    print(title, "・".join(f"{name} {part['paid'].sum() / part['stake'].sum():.1%}（{int((part['paid'] > 0).sum())}/{len(part)}）" for name, part in parts.items()), flush=True)


def wobble(races: pd.DataFrame, final_days: int) -> None:
    """最後の期間と同じ開催日の数を、日ごとに（戻しながら）引いたときの回収率の幅。"""
    rng = np.random.default_rng(SEED)
    for period in replay.PERIODS:
        days = sorted(odds.races(base.BANEI, period)["race_id"].str[:8].unique())
        table = races.groupby(races.index.str[:8])[["stake", "paid"]].sum().reindex(days, fill_value=0).to_numpy()
        some = table[rng.integers(0, len(days), (DRAWS, final_days))].sum(axis=1)
        rate = some[:, 1] / some[:, 0]
        print(f"{period} から {final_days} 日を引く: 5〜95% {np.quantile(rate, .05):.0%}〜{np.quantile(rate, .95):.0%}・標準のずれ {rate.std():.1%}・100% を超える {(rate > 1).mean():.0%}")


def main() -> None:
    if sys.argv[1] == "学ぶ":
        learn()
        return
    book = money.Book.read()
    races = per_race(replay.saved(), book)
    show("保存分（半年ごとの学び直し）", races)
    wobble(races, 110)
    n06_stage2.scores = quarterly_scores
    horses, table = pipeline.tables("作る＋選ぶ", replay.MINUTES, replay.SEEDS)["混ぜる"]
    bets = replay.bets_of(horses, table, book)
    show("四半期ごとの学び直し", per_race(bets, book))
    keys = ["race_id", "ticket", "a", "b", "c"]
    print("同じ買い目", len(bets.merge(replay.saved(), on=keys)), "/ 保存分", len(replay.saved()), "/ 作り直し", len(bets))


if __name__ == "__main__":
    main()
