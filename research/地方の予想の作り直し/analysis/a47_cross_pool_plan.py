"""発走前に見える券種の間のずれを、勝つ確率と、締め切りまでの動きの両方に入れて、単勝1点を買ったときの成績を数える。

    uv run python "research/地方の予想の作り直し/analysis/a47_cross_pool_plan.py" 12

- 出発点は、いちばん良い形（a34 の tw: 学びを移した予想 ＋「勝ったときの動き」の期待値）。買い方の形も線の決め方も同じ（勝つ確率 5% 以上で、期待値がいちばん高い馬を1点）。
- 足すもの: a44 が作った券種の間のずれ（複勝・枠連、あれば馬連）。
  ・勝つ確率: レースの中の softmax で、出発点の確率に、ずれの足し算を掛ける。
  ・動き: 勝った馬だけで、「確定 ÷ 買う時刻」の log を、今の予想とずれの足し算で当てる（買って当たったときのオッズがほしいので、勝った馬で合わせる）。
- 重みは、当てるレースの月より前のレースだけで決める（毎月決め直す。最初の月は 2024-07 の1か月分を使うので、数えるのは 2024-08 から）。
- 物差しは a34 と同じ（購入率・上位5件を除いた回収率・半年ごと）。採る・採らないは、a44 と同じ対数尤度の差 ÷ 標準誤差 で決め、回収率では選ばない。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/47-券種の間のずれを入れた買い方-K<K>.md。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("LOCAL_REBUILD_SHAPE", "b5")

import a16_strategies as plans  # noqa: E402
import a21_softmax  # noqa: E402
import a34_transfer_plans as transfer_plans  # noqa: E402
import a43_final_pools as final_pools  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

FIRST_MONTH = "2024-08"
GAPS = {"複勝": ["g_place", "g_place_move"], "枠連": ["g_bracket", "g_bracket_move"], "馬連": ["g_quinella", "g_quinella_move"]}
RIDGE = 5.0


def ready(offset: int) -> pd.DataFrame:
    table = transfer_plans.load(offset, False)
    live = pd.read_parquet(common.DATA / f"live-strength-K{offset}.parquet")
    names = [name for some in GAPS.values() for name in some]
    table = table.merge(live[["race_id", "horse_no", *names]], on=["race_id", "horse_no"], how="left")
    table[names] = table[names].fillna(0.0)
    return table.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)


def usable(table: pd.DataFrame) -> pd.Series:
    """重みを決めるのに使える馬（出走して確定オッズがあり、勝ち馬がちょうど1頭のレース）。"""
    good = table["ran"] & table["final_odds"].notna()
    winners = (table["won"] * good).groupby(table["race_id"]).transform("sum")
    return good & (winners == 1)


def matrix(part: pd.DataFrame, names: list[str]) -> np.ndarray:
    return np.column_stack([np.log(part["pw_tw"].clip(lower=1e-6)), *[part[name] for name in names]])


def monthly(table: pd.DataFrame, names: list[str], label: str) -> pd.DataFrame:
    """月ごとに、その月より前のレースだけで決めた重みで、勝つ確率（pw_<label>）と動き（move_<label>）を作る。"""
    good = usable(table).to_numpy()
    month = table["race_date"].str[:7]
    p, move = np.full(len(table), np.nan), np.full(len(table), np.nan)
    x, won = matrix(table, names), table["won"].to_numpy(float)
    drift_x = np.column_stack([np.ones(len(table)), table["move_tw"].clip(-1.5, 1.5), *[table[name] for name in names]])
    for now in sorted(month.unique()):
        if now < FIRST_MONTH:
            continue
        past, here = (month < now).to_numpy() & good, (month == now).to_numpy()
        weights = final_pools.fit(x[past], won[past], a21_softmax.race_starts(table.loc[past, "race_id"]), ridge=RIDGE)
        p[here] = a21_softmax.group_softmax(x[here] @ weights, a21_softmax.race_starts(table.loc[here, "race_id"]))
        winners = past & (won == 1)
        a, b = drift_x[winners], table.loc[winners, "drift"].to_numpy(float)
        prior = np.array([0.0, 1.0] + [0.0] * len(names))          # 何も分からなければ、今の動きの予想のまま
        move[here] = drift_x[here] @ (prior + np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (b - a @ prior)))
    table[f"pw_{label}"], table[f"move_{label}"] = p, move
    table[f"ev_{label}"] = table[f"pw_{label}"] * table["win"] * np.exp(np.clip(move, -1.5, 1.5))
    table[f"order_{label}"] = table.groupby("race_id")[f"pw_{label}"].rank(ascending=False, method="first")
    return table


def likelihood_rows(parts: dict[str, pd.DataFrame], labels: dict[str, str]) -> list[list[str]]:
    rows = []
    for label, title in labels.items():
        row = [title]
        for part in parts.values():
            some = part[usable(part) & (part["won"] == 1)]
            gap = np.log(some[f"pw_{label}"]) - np.log(some["pw_base"])
            row += [f"{np.log(some[f'pw_{label}']).mean():.4f}", f"{gap.mean():+.4f}", f"{gap.mean() / max(gap.std(ddof=1), 1e-9) * len(gap) ** 0.5:+.1f}"]
        rows.append(row)
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 12
    table = ready(offset)
    have = {name: columns for name, columns in GAPS.items() if (table[columns[0]] != 0).any()}
    sets = {"base": ("足さない（重みの決め直しだけ）", []), **{f"g{number}": (f"＋{name}", columns) for number, (name, columns) in enumerate(have.items())},
            "all": ("＋" + "・".join(have), [name for columns in have.values() for name in columns])}
    for label, (_, names) in sets.items():
        table = monthly(table, names, label)
    table = table[table["race_date"].str[:7] >= FIRST_MONTH].copy()
    parts = {period: table[frame.period_mask(table["race_date"], period)].copy() for period in ("作る", "選ぶ")}
    labels = {label: title for label, (title, _) in sets.items()}
    out = [f"# 券種の間のずれを入れた買い方（単勝1点・発走 {offset} 分前）", "",
           "使うのは、発走前に本当に見えていた断面だけ。重みは毎月、その月より前のレースだけで決め直した（数えるのは 2024-08 から）。最後の評価の期間は含めていない。", "",
           "## 勝ち馬の当たり具合（足さない形との差）", "",
           common.table(["形", *[f"{period}の{what}" for period in parts for what in ("対数尤度", "差", "差 ÷ 標準誤差")]], likelihood_rows(parts, labels)), ""]
    pay, rows, halves = frame.payouts(), [], []
    universes, gone = {name: frame.universe(part) for name, part in parts.items()}, {name: frame.refunds(part) for name, part in parts.items()}
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    for label, title in {"tw": "いちばん良い形（今まで）", **labels}.items():
        for rate in transfer_plans.RATES:
            line, both = transfer_plans.line_for(parts["作る"], label, rate), []
            for period, part in parts.items():
                done = settle.settle(plans.plan_bets(part, plans.Plan(f"{title} {rate:.0%}", p_min=transfer_plans.P_MIN, ev_min=line), label), pay, gone[period])
                rows.append([title, f"{rate:.0%}", f"{line:.2f}", period, *transfer_plans.cells(done, universes[period])])
                both.append(done)
            done = pd.concat(both, ignore_index=True)
            halves.append([title, f"{rate:.0%}", *transfer_plans.half_cells(done, done["race_id"].map(dates))])
    out += ["## 購入率の線ごとの成績", "", common.table(["形", "購入率の線", "期待値の線", "期間", *transfer_plans.KEYS, "回収率の 95% の幅"], rows), "",
            "## 半年ごとの回収率（買ったレースの数）", "", common.table(["形", "購入率の線", *transfer_plans.HALVES], halves), ""]
    (common.REPORTS / f"47-券種の間のずれを入れた買い方-K{offset}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
