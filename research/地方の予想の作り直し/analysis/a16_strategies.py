"""5つの買い方（A 安定・B バランス・C 高収益・D 穴・E 切り替え）と、比べる基準（現行・1番人気・人気順・オッズだけ・能力だけ）の成績。

    uv run python "research/地方の予想の作り直し/analysis/a16_strategies.py" 12                # 作る期間と選ぶ期間
    uv run python "research/地方の予想の作り直し/analysis/a16_strategies.py" 12 --final        # 最後の評価の期間（1回だけ見る）

買い方の線は 2026-12-27 に、作る期間の成績で決めて固定した（選ぶ期間で確かめた）。最後の評価の期間の成績では動かさない。
- 勝つ確率 = 買う時刻の予想（full）の 1 着の確率を、レースの中で合計 1 にそろえたもの。
- 期待値 = 勝つ確率 × 買う時刻の単勝オッズ × 予想したオッズの動き（締め切りまでに下がる馬は、その分を引いて見る）。
- 軸 = 条件に合う馬のうち、期待値がいちばん高い 1 頭。相手 = 軸を除いた、勝つ確率の高い順。
1点 100 円。払戻は確定の値。買ったあとに取消・除外になった馬を含む買い目は返還。
出力は reports/地方の予想の作り直し/09-買い方の比べ.md（--final のときは 10-最後の評価.md）。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import frame  # noqa: E402
import settle  # noqa: E402


@dataclass(frozen=True)
class Plan:
    """1つの買い方。軸の条件と、軸から組む券種。"""

    name: str
    p_min: float
    ev_min: float
    rank_from: int = 1                      # 軸にできる、そのときの人気（この番人気以下）
    win: bool = True
    place: bool = False
    exacta_to: int = 0                      # 馬単: 軸 → 相手の上位 n 頭
    wide_to: int = 0                        # ワイド: 軸 − 相手の上位 n 頭


PLANS = {
    "A 安定型": Plan("A 安定型", p_min=0.15, ev_min=1.05, place=True),
    "B バランス型": Plan("B バランス型", p_min=0.05, ev_min=1.15),
    "C 高収益型": Plan("C 高収益型", p_min=0.10, ev_min=1.15, exacta_to=3),
    "D 穴馬・高配当型": Plan("D 穴馬・高配当型", p_min=0.05, ev_min=1.15, rank_from=5, wide_to=2),
}
SUMMARY_KEYS = ["購入レース", "購入率", "1日の購入レース", "買い目の無い日", "最長の買い目なしの日数", "レースの的中率", "買い目の的中率", "平均点数", "的中の払戻の平均", "的中の払戻の中央",
                "最大連敗", "最長の的中なしの日数", "購入額", "払戻額", "純利益", "回収率", "1レースの利益", "1日の利益", "最大の落ち込み", "黒字の日の割合", "黒字の月の割合",
                "払戻の上位1件を除いた回収率", "払戻の上位5件を除いた回収率", "払戻の上位10件を除いた回収率", "返還の点数"]
RATES = {"購入率", "レースの的中率", "買い目の的中率", "回収率", "黒字の日の割合", "黒字の月の割合", "払戻の上位1件を除いた回収率", "払戻の上位5件を除いた回収率", "払戻の上位10件を除いた回収率"}


def prepare(table: pd.DataFrame, kinds: tuple[str, ...] = ("full", "mkt", "abl")) -> pd.DataFrame:
    """勝つ確率（レースの中で合計 1）・期待値・勝つ確率の順を、材料の組ごとに付ける。"""
    for kind in kinds:
        table[f"pw_{kind}"] = frame.normalize_in_race(table, f"won_{kind}")
        table[f"ev_{kind}"] = table[f"pw_{kind}"] * table["win"] * np.exp(table[f"drift_{kind}"].clip(-1.5, 1.5))
        table[f"order_{kind}"] = table.groupby("race_id")[f"pw_{kind}"].rank(ascending=False, method="first")
    return table


def axis_of(table: pd.DataFrame, plan: Plan, kind: str = "full") -> pd.DataFrame:
    pool = table[(table[f"pw_{kind}"] >= plan.p_min) & (table[f"ev_{kind}"] >= plan.ev_min) & (table["m_rank"] >= plan.rank_from)]
    return pool.loc[pool.groupby("race_id")[f"ev_{kind}"].idxmax(), ["race_id", "horse_no", "m_rank", "win"]].rename(columns={"horse_no": "a", "m_rank": "pop", "win": "odds"})


def partners_of(table: pd.DataFrame, axis: pd.DataFrame, count: int, kind: str = "full") -> pd.DataFrame:
    """軸を除いた、勝つ確率の高い順の上位 ``count`` 頭（1行 = 軸と相手の1組）。"""
    rest = table[["race_id", "horse_no", f"order_{kind}"]].merge(axis, on="race_id")
    rest = rest[rest["horse_no"] != rest["a"]].sort_values(["race_id", f"order_{kind}"])
    rest = rest[rest.groupby("race_id").cumcount() < count]
    return rest.rename(columns={"horse_no": "b"})[["race_id", "a", "b", "pop", "odds"]]


def plan_bets(table: pd.DataFrame, plan: Plan, kind: str = "full", only: pd.Index | None = None) -> pd.DataFrame:
    axis = axis_of(table, plan, kind)
    if only is not None:
        axis = axis[axis["race_id"].isin(only)]
    parts = []
    if plan.win:
        parts.append(axis.assign(ticket="単勝", b=0, c=0))
    if plan.place:
        field = table.drop_duplicates("race_id").set_index("race_id")["m_field"]
        parts.append(axis[axis["race_id"].map(field) >= 5].assign(ticket="複勝", b=0, c=0))
    if plan.exacta_to:
        parts.append(partners_of(table, axis, plan.exacta_to, kind).assign(ticket="馬単", c=0))
    if plan.wide_to:
        parts.append(partners_of(table, axis, plan.wide_to, kind).assign(ticket="ワイド", c=0))
    bets = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["race_id", "a", "b", "c", "ticket", "pop", "odds"])
    return bets.assign(stake=100.0, plan=plan.name)


def switching_bets(table: pd.DataFrame) -> pd.DataFrame:
    """E 切り替え型: レースごとに、A の条件の馬がいれば A の買い方、いなくて D の条件の馬がいれば D、どちらでもなく B の条件の馬がいれば B。"""
    first = plan_bets(table, PLANS["A 安定型"])
    taken = set(first["race_id"])
    second = plan_bets(table, PLANS["D 穴馬・高配当型"])
    second = second[~second["race_id"].isin(taken)]
    taken |= set(second["race_id"])
    third = plan_bets(table, PLANS["B バランス型"])
    third = third[~third["race_id"].isin(taken)]
    return pd.concat([first, second, third], ignore_index=True).assign(plan="E 切り替え型")


def baseline_bets(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    favorite = table[table["m_rank"] == 1][["race_id", "horse_no", "m_rank", "win"]].rename(columns={"horse_no": "a", "m_rank": "pop", "win": "odds"})
    top = table[table["order_full"] == 1][["race_id", "horse_no", "m_rank", "win"]].rename(columns={"horse_no": "a", "m_rank": "pop", "win": "odds"})
    ranked = table[table["m_rank"] <= 3].pivot_table(index="race_id", columns="m_rank", values="horse_no", aggfunc="first").dropna()
    ranked.columns = ["a", "b", "c"]
    ranked = ranked.astype(int).reset_index().assign(pop=1, odds=np.nan)
    order = pd.concat([favorite.assign(ticket="単勝", b=0, c=0), ranked.assign(ticket="馬連", c=0), ranked.assign(ticket="3連複")], ignore_index=True)
    return {
        "1番人気の単勝（全レース）": favorite.assign(ticket="単勝", b=0, c=0, stake=100.0),
        "人気順（単勝 1番人気・馬連 1−2番人気・3連複 1−2−3番人気）": order.assign(stake=100.0),
        "◎ の単勝（勝つ確率 1 位・全レース）": top.assign(ticket="単勝", b=0, c=0, stake=100.0),
        "オッズだけの予想で B の決まり": plan_bets(table, PLANS["B バランス型"], "mkt"),
        "能力だけの予想で B の決まり": plan_bets(table, PLANS["B バランス型"], "abl"),
    }


def current_bets(races: pd.Series) -> pd.DataFrame | None:
    """現行の決まり（a02 の再現）の買い目のうち、対象のレースの分。材料の表が無い期間は None。"""
    try:
        import a02_current_diag as current

        horses, _, _ = current.load()
    except (FileNotFoundError, OSError):
        return None
    chosen = current.picks(horses, current.Rule())
    bets = current.tickets(chosen[chosen["battle"]])
    bets["race_id"] = bets["race_id"].astype(str)
    return bets[bets["race_id"].isin(set(races))]


def value(key: str, number: float) -> str:
    if number != number:
        return "－"
    if key in RATES:
        return common.pct(number, 2 if key == "購入率" else 1)
    if key in ("1日の購入レース", "平均点数"):
        return f"{number:.2f}"
    return f"{number:,.0f}"


def breakdown(done: pd.DataFrame, table: pd.DataFrame) -> list[str]:
    """切り口ごとの成績（年・四半期・月・競馬場・券種・軸の人気・軸のオッズ帯・頭数）。"""
    race = table.drop_duplicates("race_id").set_index("race_id")
    date = done["race_id"].map(race["race_date"])
    quarter = date.str[:4] + "Q" + ((date.str[5:7].astype(int) - 1) // 3 + 1).astype(str)
    cuts = {"年": date.str[:4], "四半期": quarter, "月": date.str[:7], "競馬場": done["race_id"].map(race["venue"]), "券種": done["ticket"],
            "軸の人気（買う時刻）": pd.cut(done["pop"], [0, 1, 2, 3, 5, 8, 99], labels=["1番人気", "2番人気", "3番人気", "4〜5番人気", "6〜8番人気", "9番人気以下"]),
            "軸の単勝オッズ（買う時刻）": pd.cut(done["odds"], [0, 2, 4, 8, 15, 30, 9999], labels=["〜2倍", "2〜4倍", "4〜8倍", "8〜15倍", "15〜30倍", "30倍〜"]),
            "頭数": pd.cut(done["race_id"].map(race["m_field"]), [0, 7, 9, 11, 99], labels=["〜7頭", "8〜9頭", "10〜11頭", "12頭〜"])}
    out = []
    for name, key in cuts.items():
        part = settle.by(done, key)
        rows = [[str(index), f"{int(row['レース']):,}", f"{int(row['点数']):,}", common.pct(row["的中率"]), common.pct(row["回収率"]), f"{row['払戻額'] - row['購入額']:,.0f}"]
                for index, row in part.iterrows()]
        out += [f"**{name}ごと**", "", common.table([name, "レース", "点数", "買い目の的中率", "回収率", "純利益"], rows), ""]
    return out


def seed_rows(offset: int, period: str, pay: pd.DataFrame) -> list[list[object]]:
    """2段目の予想の乱数の種ごとの、買い方ごとの回収率（買ったレースの数）。種 2・3 の予想がまだ無ければ、ある分だけ。"""
    rows = []
    for seed in (1, 2, 3):
        if not (common.DATA / f"stage2-K{offset}-s{seed}.parquet").exists():
            continue
        table = prepare(frame.deck(offset, period, seed), ("full",))
        universe, gone = frame.universe(table), frame.refunds(table)
        sets = {name: plan_bets(table, plan) for name, plan in PLANS.items()}
        sets["E 切り替え型"] = switching_bets(table)
        cells: list[object] = [seed]
        for bets in sets.values():
            result = settle.summary(settle.settle(bets, pay, gone), universe)
            cells.append(f"{common.pct(result['回収率'])}（{int(result['購入レース']):,}）")
        rows.append(cells)
    return rows


def main() -> None:
    common.lower_priority()
    offset = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 12
    final = "--final" in sys.argv
    periods = ("最後", "だれも見ていない") if final else ("作る", "選ぶ")
    if final:
        with open(common.DATA / "final-access.log", "a", encoding="utf-8") as handle:
            handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} a16_strategies.py K={offset}\n")
    pay = frame.payouts()
    out = [f"# {'最後の評価' if final else '買い方の比べ（作る期間と選ぶ期間）'}（発走 {offset} 分前）", "",
           "買い方の線は作る期間で決めて固定した。1点 100 円・払戻は確定の値・返還は買った額から除く。95% の幅は開催日ごとの再抽出。", ""]
    for period in periods:
        table = prepare(frame.deck(offset, period))
        if table.empty:
            continue
        universe = frame.universe(table)
        gone = frame.refunds(table)
        sets = {name: plan_bets(table, plan) for name, plan in PLANS.items()}
        sets["E 切り替え型"] = switching_bets(table)
        sets.update(baseline_bets(table))
        now = current_bets(universe.races["race_id"])
        if now is not None and len(now):
            sets["現行の決まり（勝負のレースの 10 点）"] = now
        settled = {name: settle.settle(bets, pay, gone) for name, bets in sets.items()}
        for name, bets in sets.items():
            for column in ("pop", "odds"):
                settled[name][column] = bets[column].to_numpy() if column in bets else np.nan
        stats = {name: settle.summary(done, universe) for name, done in settled.items()}
        days = {name: settle.day_frame(done, universe) for name, done in settled.items()}
        head = ["項目", *settled]
        rows = [[key, *[value(key, stats[name][key]) for name in settled]] for key in SUMMARY_KEYS]
        rows.append(["回収率の 95% の幅", *["〜".join(common.pct(edge, 0) for edge in settle.interval(days[name])) for name in settled]])
        base = "現行の決まり（勝負のレースの 10 点）" if "現行の決まり（勝負のレースの 10 点）" in days else "1番人気の単勝（全レース）"
        gaps = []
        for name in settled:
            point, low, high = settle.difference_interval(days[name], days[base])
            gaps.append("－" if name == base else f"{point * 100:+.0f}（{low * 100:+.0f}〜{high * 100:+.0f}）")
        rows.append([f"回収率の差（{base} との差・ポイント）", *gaps])
        first_day, last_day = table["race_date"].min(), table["race_date"].max()
        out += [f"## {period}期間（{first_day}〜{last_day}・{len(universe.races):,} レース・{len(universe.days())} 開催日）", "", common.table(head, rows), ""]
        seeds = seed_rows(offset, period, pay)
        if len(seeds) > 1:
            out += [f"### 乱数の種ごとの回収率（買ったレースの数）（{period}期間）", "", "買う時刻の予想を、乱数の種だけ変えて学び直したときの成績。上の表は種 1。", "",
                    common.table(["乱数の種", *PLANS, "E 切り替え型"], seeds), ""]
        for name in [*PLANS, "E 切り替え型"]:
            out += [f"### {name} の切り口ごとの成績（{period}期間）", "", *breakdown(settled[name], table)]
    target = common.REPORTS / ("10-最後の評価.md" if final else "09-買い方の比べ.md")
    if offset != 12:
        target = target.with_name(target.stem + f"-K{offset}.md")
    target.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(line for line in out if line.startswith("|") or line.startswith("## "))[:6000])


if __name__ == "__main__":
    main()
