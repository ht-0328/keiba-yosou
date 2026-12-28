"""学びを移した予想（a32）で買ったときの成績を、買い方の比べ（a16）と同じ物差しで出す。

    uv run python "research/地方の予想の作り直し/analysis/a34_transfer_plans.py" 12 [--quarterly]
    uv run python "research/地方の予想の作り直し/analysis/a34_transfer_plans.py" 12 [--quarterly] --final   # 最後の評価（1回だけ。先に a32 --final で予想を保存しておく）

- 勝つ確率を差し替えるだけで、買い方の形は a16 と同じ（軸 = 勝つ確率 5% 以上で、期待値がいちばん高い馬。単勝1点）。
- 期待値の線は、作る期間で「購入率が 10%・20%・30% になる線」に決めて、選ぶ期間にそのまま当てる（選ぶ期間の成績では動かさない）。
- 比べる予想: 今の2段目（full）／学びを移した予想（tr）／2つの平均（tm）／学びを移した予想で、期待値のオッズの動きを「勝ったときの動き」（a28）にしたもの（tw）。
- 物差し: 購入率・1日の購入レース・的中率・回収率・払戻の上位 1・5・10 件を除いた回収率・最大連敗・最大の落ち込み・黒字の月の割合・95% の幅・半年ごとの回収率。
- a16 の A〜D の買い方（線は前に決めたまま）を、学びを移した予想で組んだときの成績も出す。
最後の評価の期間は読まない。出力は reports/地方の予想の作り直し/34-学びを移した予想の買い方.md。
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import a16_strategies as plans  # noqa: E402
import a32_transfer  # noqa: E402
import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402

KINDS = {"full": "今の2段目", "tr": "学びを移した予想", "tm": "2つの平均", "tw": "学びを移した予想（勝ったときの動きで期待値）"}
RATES = (0.10, 0.20, 0.30)
P_MIN = 0.05
KEYS = ["購入レース", "購入率", "1日の購入レース", "買い目の無い日", "レースの的中率", "的中の払戻の平均", "最大連敗", "回収率", "払戻の上位1件を除いた回収率", "払戻の上位5件を除いた回収率",
        "払戻の上位10件を除いた回収率", "最大の落ち込み", "黒字の月の割合"]
FINAL_SPANS = {"2026 年 4〜6 月": ("2026-04-01", "2026-07-01"), "2026 年 7〜9 月": ("2026-07-01", "2026-10-01"), "2026 年 10〜12 月": ("2026-10-01", "2027-01-01")}
HALVES = {"2024 年後半": ("2024-07-01", "2025-01-01"), "2025 年前半": ("2025-01-01", "2025-07-01"), "2025 年後半": ("2025-07-01", "2026-01-01"), "2026 年 1〜3 月": ("2026-01-01", "2026-04-01")}


def load(offset: int, quarterly: bool, period: str = "作る＋選ぶ") -> pd.DataFrame:
    """買う時刻の表に、学びを移した予想の確率・期待値・順を付ける（``period`` が「最後」のときは、最後の評価の期間の表）。"""
    table = plans.prepare(frame.deck(offset, period), ("full",))
    moved = pd.read_parquet(common.DATA / f"transfer-K{offset}{a32_transfer.file_tag(quarterly, period)}.parquet")[["race_id", "horse_no", "p_close"]]
    table = table.merge(moved, on=["race_id", "horse_no"], how="left")
    table["pw_tr"] = frame.normalize_in_race(table.assign(p_close=table["p_close"].fillna(1e-6)), "p_close")
    table["pw_tm"] = (table["pw_full"] + table["pw_tr"]) / 2.0
    table["pw_tw"] = table["pw_tr"]
    table["move_tw"] = table["drift_full"].clip(-1.5, 1.5)
    value = common.DATA / f"value-K{offset}.parquet"          # a28 の「勝ったときの動き」（最後の評価の期間の分は無いので、そのときは平均の動きのまま）
    if value.exists() and period != "最後":
        table = table.merge(pd.read_parquet(value)[["race_id", "horse_no", "drift_win"]], on=["race_id", "horse_no"], how="left")
        table["move_tw"] = table["drift_win"].fillna(table["move_tw"])
    for kind, move in (("tr", "drift_full"), ("tm", "drift_full"), ("tw", "move_tw")):
        table[f"ev_{kind}"] = table[f"pw_{kind}"] * table["win"] * np.exp(table[move].clip(-1.5, 1.5))
        table[f"order_{kind}"] = table.groupby("race_id")[f"pw_{kind}"].rank(ascending=False, method="first")
    return table


def line_for(build: pd.DataFrame, kind: str, rate: float) -> float:
    """作る期間で、購入率が ``rate`` になる期待値の線（レースごとの、軸の候補の期待値の最大を並べた境目）。"""
    pool = build[build[f"pw_{kind}"] >= P_MIN]
    best = pool.groupby("race_id")[f"ev_{kind}"].max()
    return float(best.nlargest(max(1, int(round(build["race_id"].nunique() * rate)))).min())


def cells(done: pd.DataFrame, universe: settle.Universe) -> list[str]:
    stats = settle.summary(done, universe)
    low, high = settle.interval(settle.day_frame(done, universe))
    return [plans.value(key, stats[key]) for key in KEYS] + [f"{common.pct(low, 0)}〜{common.pct(high, 0)}"]


def half_cells(done: pd.DataFrame, dates: pd.Series) -> list[str]:
    out = []
    for first, end in HALVES.values():
        part = done[(dates >= first) & (dates < end) & (done["stake"] > 0)]
        out.append(f"{common.pct(part['paid'].sum() / part['stake'].sum())}（{len(part):,}）" if len(part) else "－")
    return out


def final_run(offset: int, quarterly: bool) -> None:
    """最後の評価（1回だけ）。期待値の線は作る期間で決めた値のまま。見た時刻を data/final-access.log に残す。"""
    with open(common.DATA / "final-access.log", "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} a34_transfer_plans.py --final K={offset} quarterly={quarterly}\n")
    build = load(offset, quarterly)
    build = build[frame.period_mask(build["race_date"], "作る")]
    table = load(offset, quarterly, "最後")
    pay = frame.payouts()
    date_of = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    spans = {name: (first, end) for name, (first, end) in FINAL_SPANS.items() if (table["race_date"] >= first).any()}
    out = [f"# 最後の評価: 学びを移した予想（発走 {offset} 分前{'・四半期ごとに学び直し' if quarterly else ''}）", "",
           "単勝1点（勝つ確率 5% 以上で、期待値がいちばん高い馬）。期待値の線は作る期間で決めた値のまま。1点 100 円・払戻は確定の値。95% の幅は開催日ごとの再抽出。",
           "この期間の成績を見たあとは、形も線も直さない。", ""]
    head = ["予想", "購入率の線", "期待値の線", "期間", *KEYS, "回収率の 95% の幅"]
    rows, pieces = [], []
    for kind, title in KINDS.items():
        if kind == "tw":          # その期間の「勝ったときの動き」は作っていない
            continue
        for rate in RATES:
            line = line_for(build, kind, rate)
            plan = plans.Plan(f"{title} {rate:.0%}", p_min=P_MIN, ev_min=line)
            for period in ("最後", "だれも見ていない"):
                part = table[frame.period_mask(table["race_date"], period)].copy()
                done = settle.settle(plans.plan_bets(part, plan, kind), pay, frame.refunds(part))
                rows.append([title, f"{rate:.0%}", f"{line:.2f}", period, *cells(done, frame.universe(part))])
                if period == "最後":
                    dates = done["race_id"].map(date_of)
                    bought = done["stake"] > 0
                    pieces.append([title, f"{rate:.0%}", *[f"{common.pct(done.loc[bought & (dates >= first) & (dates < end), 'paid'].sum() / max(done.loc[bought & (dates >= first) & (dates < end), 'stake'].sum(), 1.0))}"
                                                          f"（{int((bought & (dates >= first) & (dates < end)).sum()):,}）" for first, end in spans.values()]])
    favorite = table[table["m_rank"] == 1][["race_id", "horse_no", "m_rank", "win"]].rename(columns={"horse_no": "a", "m_rank": "pop", "win": "odds"}).assign(ticket="単勝", b=0, c=0, stake=100.0)
    for period in ("最後", "だれも見ていない"):
        part = table[frame.period_mask(table["race_date"], period)].copy()
        done = settle.settle(favorite[favorite["race_id"].isin(set(part["race_id"]))], pay, frame.refunds(part))
        rows.append(["1番人気の単勝（全レース）", "－", "－", period, *cells(done, frame.universe(part))])
    out += ["## 購入率の線ごとの成績", "", common.table(head, rows), "", "## 四半期ごとの回収率（買ったレースの数）", "", common.table(["予想", "購入率の線", *spans], pieces), ""]
    (common.REPORTS / f"35-最後の評価（学びを移した予想{'・四半期ごと' if quarterly else ''}）{a32_transfer.shape()['tag']}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 12
    quarterly = "--quarterly" in sys.argv
    if "--final" in sys.argv:
        final_run(offset, quarterly)
        return
    table = load(offset, quarterly)
    pay = frame.payouts()
    parts = {period: table[frame.period_mask(table["race_date"], period)].copy() for period in ("作る", "選ぶ")}
    universes = {period: frame.universe(part) for period, part in parts.items()}
    gone = {period: frame.refunds(part) for period, part in parts.items()}
    date_of = table.drop_duplicates("race_id").set_index("race_id")["race_date"]
    out = [f"# 学びを移した予想の買い方（発走 {offset} 分前{'・四半期ごとに学び直し' if quarterly else ''}）", "",
           "単勝1点（勝つ確率 5% 以上で、期待値がいちばん高い馬）。期待値の線は作る期間で決めて、選ぶ期間にそのまま当てた。1点 100 円・払戻は確定の値。",
           "95% の幅は開催日ごとの再抽出。最後の評価の期間は含めていない。", ""]
    head = ["予想", "購入率の線", "期待値の線", "期間", *KEYS, "回収率の 95% の幅"]
    rows, halves = [], []
    for kind, title in KINDS.items():
        for rate in RATES:
            line = line_for(parts["作る"], kind, rate)
            plan = plans.Plan(f"{title} {rate:.0%}", p_min=P_MIN, ev_min=line)
            both = []
            for period in ("作る", "選ぶ"):
                done = settle.settle(plans.plan_bets(parts[period], plan, kind), pay, gone[period])
                rows.append([title, f"{rate:.0%}", f"{line:.2f}", period, *cells(done, universes[period])])
                both.append(done)
            done = pd.concat(both, ignore_index=True)
            halves.append([title, f"{rate:.0%}", *half_cells(done, done["race_id"].map(date_of))])
    out += ["## 購入率の線ごとの成績", "", common.table(head, rows), "",
            "## 半年ごとの回収率（買ったレースの数）", "", common.table(["予想", "購入率の線", *HALVES], halves), ""]
    rows = []
    for name, plan in plans.PLANS.items():
        for kind in ("full", "tr"):
            for period in ("作る", "選ぶ"):
                done = settle.settle(plans.plan_bets(parts[period], plan, kind), pay, gone[period])
                rows.append([name, KINDS[kind], period, *cells(done, universes[period])])
    out += ["## A〜D の買い方（線は前に決めたまま）を、学びを移した予想で組んだとき", "", common.table(["買い方", "予想", "期間", *KEYS, "回収率の 95% の幅"], rows), ""]
    name = "34-学びを移した予想の買い方" + ("（四半期ごとに学び直し）" if quarterly else "") + (f"-K{offset}" if offset != 12 else "") + str(a32_transfer.shape()["tag"]) + ".md"
    (common.REPORTS / name).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
