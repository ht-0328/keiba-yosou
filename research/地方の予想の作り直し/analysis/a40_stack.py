"""学びを移した予想に、買う時刻の情報を少ない重みで足し合わせる（単勝）。

    LOCAL_REBUILD_SHAPE=b5 uv run python "research/地方の予想の作り直し/analysis/a40_stack.py" 12

学びを移した予想（a32）と、締め切りのオッズを知っていた場合の予想の差は、「締め切りの市場の読み」の誤差から来る。
a34 では2つの予想を半分ずつ平均しただけだった。ここでは、レースの中の勝ち馬を当てる重みを、過去の月だけから決める。

- 材料（どれも買う時刻に見えるもの）: log(学びを移した予想)・log(今の2段目)・log(買う時刻の市場)・直前 10 分と 45 分のオッズの動き。
- 月 M のレースには、M の 1 日より前のレースで決めた重みを使う。始めの WARMUP か月は、学びを移した予想のまま。
- 採る決まり（見る前に決めた）: 作る期間の勝ち馬の対数尤度が、学びを移した予想より良く、レースごとの差の平均 ÷ 標準誤差 が 2 を超えること。
  組み合わせは「材料を全部」の1つだけ（途中の組は、どの材料が効いたかを見るために出すだけで、選ばない）。
- 買い方は a34 と同じ（単勝1点・勝つ確率 5% 以上・期待値の線は作る期間の購入率から）。期待値のオッズの動きは「勝ったときの動き」（a28）。
最後の評価の期間は読まない。出力は data/stack-K<K>.parquet と reports/地方の予想の作り直し/40-買う時刻の情報を足し合わせる.md。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a16_strategies as plans  # noqa: E402
import a21_softmax  # noqa: E402
import a34_transfer_plans as transfer_plans  # noqa: E402
import a39_ability_sets  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

WARMUP = 3
RIDGE = 1.0
COLUMNS = {"x_tr": "学びを移した予想", "x_full": "今の2段目", "x_now": "買う時刻の市場", "x_move10": "直前10分の動き", "x_move45": "直前45分の動き"}
GROUPS = {"学びを移した予想＋今の2段目": ["x_tr", "x_full"], "＋買う時刻の市場": ["x_tr", "x_full", "x_now"], "材料を全部": list(COLUMNS)}
CHOSEN = "材料を全部"


def fit_weights(x: np.ndarray, won: np.ndarray, starts: np.ndarray, rounds: int = 25) -> np.ndarray:
    """レースの中の勝ち馬を当てる重み（条件つきロジット。ニュートン法・始めの重みは先頭の材料だけ 1、そこへ弱く引き戻す）。"""
    base = np.zeros(x.shape[1])
    base[0] = 1.0
    weight = base.copy()
    sizes = np.diff(np.append(starts, len(x)))
    for _ in range(rounds):
        p = a21_softmax.group_softmax(x @ weight, starts)
        centered = x - np.repeat(np.add.reduceat(x * p[:, None], starts, axis=0), sizes, axis=0)
        slope = x.T @ (won - p) - RIDGE * (weight - base)
        curve = (centered * p[:, None]).T @ centered + RIDGE * np.eye(x.shape[1])
        step = np.linalg.solve(curve, slope)
        weight = weight + step
        if np.abs(step).max() < 1e-8:
            break
    return weight


def materials(table: pd.DataFrame) -> pd.DataFrame:
    """足し合わせる材料。動きは、欠けていれば 0（動きなし）と見る。"""
    out = pd.DataFrame({"x_tr": np.log(table["pw_tr"].clip(lower=1e-6)), "x_full": np.log(table["pw_full"].clip(lower=1e-6)), "x_now": np.log(table["m_prob"].clip(lower=1e-6))})
    for minutes in (10, 45):
        out[f"x_move{minutes}"] = table[f"m_move{minutes}"].fillna(0.0).clip(-1.5, 1.5)
    return out.astype(float)


def stacked(table: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """月ごとに、前の月までで決めた重みで合わせた勝つ確率と、月ごとの重み。``table`` はレースの順に並んでいること。"""
    x = materials(table)[names].to_numpy()
    won = ((table["won"] == 1) & table["ran"]).to_numpy(dtype=float)
    month = table["race_date"].str[:7].to_numpy()
    single = pd.Series(won).groupby(table["race_id"].to_numpy()).transform("sum").to_numpy() == 1          # 勝ち馬がちょうど1頭のレースだけで学ぶ
    months = sorted(set(month))
    p, used = table["pw_tr"].to_numpy(dtype=float).copy(), []
    for index, current in enumerate(months):
        if index < WARMUP:
            continue
        past, now = (month < current) & single, month == current
        weight = fit_weights(x[past], won[past], a21_softmax.race_starts(table.loc[past, "race_id"]))
        p[now] = a21_softmax.group_softmax(x[now] @ weight, a21_softmax.race_starts(table.loc[now, "race_id"]))
        used.append([current, *weight])
    return p, pd.DataFrame(used, columns=["月", *names])


def winner_log(table: pd.DataFrame, p: np.ndarray) -> pd.Series:
    won = ((table["won"] == 1) & table["ran"]).to_numpy()
    return pd.Series(np.log(np.clip(p[won], 1e-6, None)), index=table.loc[won, "race_id"].to_numpy()).groupby(level=0).first()


def main() -> None:
    offset = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    table = transfer_plans.load(offset, False).sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    masks = {period: frame.period_mask(table["race_date"], period).to_numpy() for period in ("作る", "選ぶ")}
    base = winner_log(table, table["pw_tr"].to_numpy(dtype=float))
    build_races, choose_races = (set(table.loc[masks[period], "race_id"]) for period in ("作る", "選ぶ"))
    rows, weights = [["学びを移した予想のまま", *[f"{base[base.index.isin(races)].mean():.4f}" for races in (build_races, choose_races)], "－", "－", "－", "－"]], None
    for title, names in GROUPS.items():
        p, used = stacked(table, names)
        logs = winner_log(table, p)
        cells = []
        for races in (build_races, choose_races):
            mean, ratio = a39_ability_sets.gain(logs[logs.index.isin(races)], base[base.index.isin(races)])
            cells += [f"{mean:+.4f}", f"{ratio:+.1f}"]
        rows.append([title, *[f"{logs[logs.index.isin(races)].mean():.4f}" for races in (build_races, choose_races)], *cells])
        if title == CHOSEN:
            table["pw_st"], weights = p, used
    table["ev_st"] = table["pw_st"] * table["win"] * np.exp(table["move_tw"].clip(-1.5, 1.5))
    table["order_st"] = table.groupby("race_id")["pw_st"].rank(ascending=False, method="first")
    table[["race_id", "horse_no", "pw_st", "ev_st"]].to_parquet(common.DATA / f"stack-K{offset}.parquet", index=False)
    pay = frame.payouts()
    parts = {period: table[mask].copy() for period, mask in masks.items()}
    dates = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    plan_rows, half_rows = [], []
    for kind, title in (("tw", "学びを移した予想のまま"), ("st", f"足し合わせ（{CHOSEN}）")):
        for rate in transfer_plans.RATES:
            line = transfer_plans.line_for(parts["作る"], kind, rate)
            plan = plans.Plan(title, p_min=transfer_plans.P_MIN, ev_min=line)
            pieces = []
            for period, part in parts.items():
                done = settle.settle(plans.plan_bets(part, plan, kind), pay, frame.refunds(part))
                plan_rows.append([title, f"{rate:.0%}", f"{line:.2f}", period, *transfer_plans.cells(done, frame.universe(part))])
                pieces.append(done)
            both = pd.concat(pieces, ignore_index=True)
            half_rows.append([title, f"{rate:.0%}", *transfer_plans.half_cells(both, both["race_id"].map(dates))])
    out = [f"# 買う時刻の情報を足し合わせる（単勝・発走 {offset} 分前）", "", "重みは、その月より前のレースだけで決めた。最後の評価の期間は含めていない。",
           "採る決まり（見る前に決めた）: 作る期間の「差 ÷ 標準誤差」が 2 を超えること。", "", "## 勝ち馬の対数尤度（0 に近いほど良い）", "",
           common.table(["予想", "作る", "選ぶ", "作るの差", "作るの差 ÷ 標準誤差", "選ぶの差", "選ぶの差 ÷ 標準誤差"], rows), "",
           "## 単勝1点の成績（期待値のオッズの動きは「勝ったときの動き」）", "",
           common.table(["予想", "購入率の線", "期待値の線", "期間", *transfer_plans.KEYS, "回収率の 95% の幅"], plan_rows), "",
           "## 半年ごとの回収率（買ったレースの数）", "", common.table(["予想", "購入率の線", *transfer_plans.HALVES], half_rows), "",
           "## 月ごとの重み", "", common.table(["月", *[COLUMNS[name] for name in GROUPS[CHOSEN]]], [[row[0], *[f"{value:.2f}" for value in row[1:]]] for row in weights.to_numpy().tolist()]), ""]
    (common.REPORTS / f"40-買う時刻の情報を足し合わせる{'' if offset == 12 else f'-K{offset}'}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
