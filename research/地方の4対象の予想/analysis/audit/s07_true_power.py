"""南関東の選んだ形の「実力」の見積もり: 当たり外れの運を除き、確定の市場と予想を混ぜた確率で、買った組がどれだけ戻るはずかを数える。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s07_true_power.py"

- 混ぜた確率 = レースの中の softmax(log 確定の市場・log 締め切りの見立ての市場・log 自分の予想・log 枠連の見方 の足し算)。重みは、相手の期間（作るには選ぶ、選ぶには作る）の当たりだけで決める。
- 運を除いた回収率 = 混ぜた確率 × 確定オッズ の平均。実際の回収率より、高い払戻の当たり外れに振られにくい。
- 混ぜた確率が買った組でも正しいかを、実際の当たりの数と比べる（ずれていれば、この見積もりも直して読む）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import a21_softmax  # noqa: E402
import chosen  # noqa: E402
import common  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import s06_expected_vs_real as facts  # noqa: E402
import terms  # noqa: E402
from fitting import fit_weights  # noqa: E402

VIEWS = ["lq", "lqc", "lqp", "ll"]


def board(offset: int, ticket: str) -> pd.DataFrame:
    """全部の組に、確定オッズ・市場の見込み・予想の3つの見方・当たり外れを付けた表（当たりがちょうど1つで、値の欠けた組の無いレースだけ）。"""
    table = pd.read_parquet(terms.path(offset, chosen.FORM), columns=[*replay.KEYS, "lqc", "lqp", "ll"], filters=[("ticket", "==", ticket)]).astype({"a": int, "b": int})
    table = table.merge(facts.finals(ticket, sorted(table["race_id"].unique())), on=replay.KEYS)          # あとで取り消した組は、確定オッズが無いので抜ける
    pay = pd.read_parquet(replay.base.DATA / "payouts.parquet", filters=[("ticket", "==", ticket)])[replay.KEYS].astype({"a": int, "b": int}).drop_duplicates().assign(won=1.0)
    table = table.merge(pay, on=replay.KEYS, how="left").fillna({"won": 0.0}).assign(lq=lambda t: -np.log(t["q"]))
    good = (table["won"].groupby(table["race_id"]).transform("sum") == 1) & np.isfinite(table[VIEWS]).all(axis=1).groupby(table["race_id"]).transform("all")
    return table[good].sort_values(["race_id", "a", "b"]).reset_index(drop=True)


def mixed(table: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray]]:
    """相手の期間で決めた重みで混ぜた確率。"""
    x, starts_all = -table[VIEWS].to_numpy(float), np.empty(len(table))
    early, weights = (table["race_id"].str[:8] < "20250701").to_numpy(), []
    for use, learn in ((early, ~early), (~early, early)):
        weight = fit_weights(x[learn], np.zeros(int(learn.sum())), a21_softmax.race_starts(table.loc[learn, "race_id"]), table.loc[learn, "won"].to_numpy(), ridge=0.1)
        starts_all[use] = a21_softmax.group_softmax(x[use] @ weight, a21_softmax.race_starts(table.loc[use, "race_id"]))
        weights.append(weight)
    return starts_all, weights


def main() -> None:
    common.lower_priority()
    kept, dice, rows = pd.read_parquet(replay.OUT / "南関東-買った組.parquet"), np.random.default_rng(3), []
    for offset, some in kept.groupby("offset", sort=False):
        parts = []
        for ticket in facts.MARKET:
            table = board(offset, ticket)
            table["mix"], weights = mixed(table)
            print(f"K={offset} {ticket}: 重み（確定の市場・見立ての市場・予想・枠連） 選ぶで決めた {weights[0].round(2)}・作るで決めた {weights[1].round(2)}", flush=True)
            parts.append(some[some["ticket"] == ticket].merge(table[[*replay.KEYS, "mix"]], on=replay.KEYS))
        joined = pd.concat(parts, ignore_index=True)
        for by in ("全体", "期間", "半年"):
            for name, each in joined.groupby(by):
                for ticket, part in (*each.groupby("ticket"), ("両方", each)):
                    spread = np.sqrt((part["mix"] * (1 - part["mix"])).sum())
                    value = part.assign(value=part["mix"] * part["final"]).groupby("race_id")["value"].agg(["sum", "size"])
                    pick = dice.integers(0, len(value), (400, len(value)))
                    wide = np.sort(value["sum"].to_numpy()[pick].sum(axis=1) / value["size"].to_numpy()[pick].sum(axis=1))
                    rows.append({"分前": offset, "区切り": name, "券種": ticket, "点数": len(part), "当たり": part["hit"].sum(), "混ぜた見込み": part["mix"].sum(), "差σ": (part["hit"].sum() - part["mix"].sum()) / spread,
                                 "運を除いた回収率": (part["mix"] * part["final"]).mean(), "下": wide[10], "上": wide[389], "実際": part["back"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(replay.OUT / "南関東-実力の見積もり.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
