"""現行の決まり（荒れるレースで勝負）を過去のレースで再現し、条件を1つずつ変えたときの成績を出す。

    uv run python "research/地方の予想の作り直し/analysis/a02_current_diag.py"

材料は前からある保存済みの表（元DB は開かない）:
- reports/tmp/地方の予想ロジック/base.parquet・scores.parquet … 締め切り 12分前のオッズ・そのオッズでの予想・現行の2つの値（買う馬らしさ・戻りの見込み）
- reports/地方の12分前の材料で買う/pay.pkl … 確定の払戻（全券種）
現行の2つの値が「前の期間だけで学んだ値」になっている 2024年7月〜2026年11月15日だけを使う。
出力は reports/地方の予想の作り直し/01-現行の再現と条件ごとの効き方.md。

注意: この期間は、現行の線（頭数 11・支持 70%・買う馬らしさ 0.55・戻りの見込み 1.0）を選ぶのに使われた期間そのもの。
ここでの現行の成績は、線を選んだ分だけ高く出ている。条件の効き方（相対的な比べ）を見るための表。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import settle  # noqa: E402

OLD = common.PROJECT / "reports" / "tmp" / "地方の予想ロジック"
PAY = common.PROJECT / "reports" / "地方の12分前の材料で買う" / "pay.pkl"
OUT = common.REPORTS / "01-現行の再現と条件ごとの効き方.md"
FROM = "2024-07-01"
#: 消 の線（道具 late_danger.py と同じ）。
DANGER_GAP, DANGER_RANK = -0.05, 5


@dataclass(frozen=True)
class Rule:
    """現行の決まりの線。1つずつ変えて比べる。"""

    field_min: int = 11
    field_max: int = 99
    share_max: float = 0.70
    share_min: float = 0.0
    likeness: float = 0.55
    payback: float = 1.0
    head_pop_from: int = 2
    use_danger: bool = True
    head_key: str = "likeness"
    near_key: str = "p3"


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sys.path.insert(0, str(OLD))
    import lab  # 前の下調べの部品（市場の物差しを、探す期間だけで合わせる）

    horses = lab.load_horses()
    horses = horses[horses["race_date"].astype(str) >= FROM].copy()
    horses["race_date"] = horses["race_date"].astype(str)
    horses["danger"] = (horses["pop12"] <= 3) & (horses["gap3"] <= DANGER_GAP) & (horses["thu3_rank"] >= DANGER_RANK)
    share = horses["m1"].where(horses["pop12"] <= 3, 0.0).groupby(horses["race_id"]).transform("sum")
    horses["share3"] = share
    races = horses.groupby("race_id").agg(race_date=("race_date", "first"), venue=("venue", "first"), field=("field", "first"), share3=("share3", "first")).reset_index()
    races["predictable"] = True
    pay = pd.read_pickle(PAY)
    parts = []
    for ticket, table in pay.items():
        rows = [(str(key[0]), ticket, *(list(key[1:]) + [0, 0])[:3], float(value)) for key, value in table.items()]
        parts.append(pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "payout"]))
    payouts = settle.normalized(pd.concat(parts, ignore_index=True).assign(stake=0.0)).drop(columns="stake")
    payouts = payouts.groupby(settle.KEYS, as_index=False)["payout"].sum()
    return horses, races, payouts


def picks(horses: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    """1行1レースの、軸（head）と相手（o1〜o4）。勝負のレースかどうか（battle）も付ける。"""
    alive = horses[~horses["danger"]] if rule.use_danger else horses
    pool = alive[(alive["pop12"] >= rule.head_pop_from) & alive[rule.head_key].notna()]
    order = pool.sort_values(["race_id", rule.head_key, "horse_no"], ascending=[True, False, True])
    head = order.drop_duplicates("race_id").set_index("race_id")
    out = head[["horse_no", "pop12", "odds12", "likeness", "payback", "field", "share3", "race_date", "venue", "won", "top3", "finish"]].rename(columns={"horse_no": "head"})
    rest = alive.merge(out[["head"]], left_on="race_id", right_index=True)
    rest = rest[rest["horse_no"] != rest["head"]]
    near = rest.sort_values(["race_id", rule.near_key, "horse_no"], ascending=[True, False, True]).drop_duplicates("race_id").set_index("race_id")["horse_no"]
    out["o1"] = near.reindex(out.index)
    others = rest.merge(out[["o1"]], left_on="race_id", right_index=True)
    others = others[others["horse_no"] != others["o1"]].sort_values(["race_id", "p3", "horse_no"], ascending=[True, False, True])
    others = others.assign(rank=others.groupby("race_id").cumcount() + 2)
    wide = others[others["rank"] <= 4].pivot(index="race_id", columns="rank", values="horse_no")
    for rank in (2, 3, 4):
        out[f"o{rank}"] = wide[rank].reindex(out.index) if rank in wide else np.nan
    out["battle"] = ((out["field"] >= rule.field_min) & (out["field"] <= rule.field_max) & (out["share3"] < rule.share_max) & (out["share3"] >= rule.share_min)
                     & (out["likeness"] >= rule.likeness) & (out["payback"] >= rule.payback))
    return out


def tickets(battle: pd.DataFrame) -> pd.DataFrame:
    """勝負のレースの買い目 10点（単勝・馬単・3連単 3点・ワイド・馬連・3連複 3点。各 100円）。相手が足りない点は作らない。"""
    rows = []
    for race, row in battle.iterrows():
        head, o1 = int(row["head"]), row["o1"]
        extra = {"pop": int(row["pop12"]), "odds": float(row["odds12"])}
        rows.append({"race_id": race, "ticket": "単勝", "a": head, "b": 0, "c": 0, **extra})
        if pd.isna(o1):
            continue
        o1 = int(o1)
        rows.append({"race_id": race, "ticket": "馬単", "a": head, "b": o1, "c": 0, **extra})
        rows.append({"race_id": race, "ticket": "ワイド", "a": head, "b": o1, "c": 0, **extra})
        rows.append({"race_id": race, "ticket": "馬連", "a": head, "b": o1, "c": 0, **extra})
        for rank in (2, 3, 4):
            third = row[f"o{rank}"]
            if pd.isna(third):
                continue
            rows.append({"race_id": race, "ticket": "3連単", "a": head, "b": o1, "c": int(third), **extra})
            rows.append({"race_id": race, "ticket": "3連複", "a": head, "b": o1, "c": int(third), **extra})
    return pd.DataFrame(rows).assign(stake=100.0) if rows else pd.DataFrame(columns=["race_id", "ticket", "a", "b", "c", "stake", "pop", "odds"])


def line(name: str, horses: pd.DataFrame, races: pd.DataFrame, payouts: pd.DataFrame, rule: Rule) -> tuple[list[object], pd.DataFrame]:
    chosen = picks(horses, rule)
    battle = chosen[chosen["battle"]]
    settled = settle.settle(tickets(battle), payouts)
    universe = settle.Universe(races)
    stats = settle.summary(settled, universe)
    low, high = settle.interval(settle.day_frame(settled, universe))
    by_ticket = settle.by(settled, "ticket")
    win = by_ticket["回収率"].get("単勝", float("nan"))
    half = settled["race_id"].map(races.set_index("race_id")["race_date"]) < common.VALID_FROM
    first, second = settled[half], settled[~half]

    def back(part: pd.DataFrame) -> float:
        return part["paid"].sum() / part["stake"].sum() if part["stake"].sum() else float("nan")

    row = [name, f"{int(stats['購入レース']):,}", common.pct(stats["購入率"], 2), f"{stats['1日の購入レース']:.2f}", f"{int(stats['買った日'])}／{int(stats['開催日'])}",
           common.pct(battle["won"].mean()), common.pct(battle["top3"].mean()), common.pct(stats["レースの的中率"]), common.pct(win), common.pct(stats["回収率"]),
           common.pct(stats["払戻の上位5件を除いた回収率"]), f"{common.pct(low, 0)}〜{common.pct(high, 0)}", common.pct(back(first)), common.pct(back(second)), int(stats["最大連敗"])]
    return row, settled


HEAD = ["変えた条件", "購入レース", "購入率", "1日の購入レース", "買った日／開催日", "軸の勝率", "軸の3着以内率", "どれか的中のレース", "単勝の回収率", "6券種の回収率",
        "払戻の上位5件を除く", "回収率の95%の幅", "2025年6月まで", "2025年7月から", "最大連敗"]


def funnel(horses: pd.DataFrame, rule: Rule) -> str:
    chosen = picks(horses, rule)
    conditions = {"11頭以上": chosen["field"] >= rule.field_min, "1〜3番人気の支持 70%未満": chosen["share3"] < rule.share_max,
                  "買う馬らしさ 0.55 以上": chosen["likeness"] >= rule.likeness, "戻りの見込み 1.0 以上": chosen["payback"] >= rule.payback}
    total = len(chosen)
    rows = [["軸を決められたレース", f"{total:,}", "100%", "－", "－"]]
    everything = np.logical_and.reduce(list(conditions.values()))
    for name, flag in conditions.items():
        others = np.logical_and.reduce([value for key, value in conditions.items() if key != name])
        rows.append([name, f"{int(flag.sum()):,}", common.pct(flag.mean()), f"{int(others.sum()):,}", f"+{int(others.sum() - everything.sum()):,}"])
    rows.append(["4つとも満たす（勝負）", f"{int(everything.sum()):,}", common.pct(everything.mean(), 2), "－", "－"])
    return common.table(["条件", "満たすレース", "割合", "この条件だけ外したときの勝負のレース", "増える分"], rows)


def marks_section(horses: pd.DataFrame) -> str:
    """全レースに1頭ずつ印を付けたときの、付け方ごとの成績（単勝・複勝は 12分前に決めて、確定の払戻で精算）。"""
    alive = horses[~horses["danger"]]

    def top(frame: pd.DataFrame, key: str, ascending: bool = False) -> pd.DataFrame:
        usable = frame[frame[key].notna()]
        return usable.sort_values(["race_id", key, "horse_no"], ascending=[True, ascending, True]).drop_duplicates("race_id")

    non_fav = alive[alive["pop12"] >= 2]
    head = top(non_fav, "likeness")
    rest = alive.merge(head[["race_id", "horse_no"]].rename(columns={"horse_no": "head"}), on="race_id")
    second = top(rest[rest["horse_no"] != rest["head"]], "p3")
    ways = {
        "現行の ◎（1番人気と消を除いた、買う馬らしさ1位）": head,
        "現行の ○（◎と消を除いた、3着以内の確率1位）": second,
        "1番人気（12分前）": top(horses, "odds12", ascending=True),
        "2番人気（12分前）": horses[horses["pop12"] == 2].drop_duplicates("race_id"),
        "勝つ確率1位（人気を問わない）": top(horses, "p1n"),
        "3着以内の確率1位（人気を問わない）": top(horses, "p3"),
        "見立て（オッズなしの予想）の勝つ確率1位": top(horses, "p1_thu"),
        "単勝の期待値1位（勝つ確率 × 12分前のオッズ・30倍以下）": top(horses[horses["odds12"] <= 30], "value1"),
        "1番人気を除いた勝つ確率1位": top(horses[horses["pop12"] >= 2], "p1n"),
        "買う馬らしさ1位（人気を問わない）": top(horses, "likeness"),
    }
    races = horses["race_id"].nunique()
    rows = []
    for name, frame in ways.items():
        second_place = (frame["finish"] <= 2).mean()
        rows.append([name, f"{len(frame):,}", common.pct(len(frame) / races, 0), f"{frame['pop12'].mean():.1f}", common.pct((frame["pop12"] == 1).mean(), 0),
                     common.pct(frame["won"].mean()), common.pct(second_place), common.pct(frame["top3"].mean()),
                     common.pct(frame["win_pay"].sum() / (100 * len(frame))), common.pct(frame["place_pay"].sum() / (100 * len(frame)))])
    return common.table(["印の付け方", "レース", "付く割合", "平均の人気", "1番人気の割合", "勝率", "連対率", "3着以内率", "単勝の回収率", "複勝の回収率"], rows)


def popularity_section(horses: pd.DataFrame) -> str:
    rows = []
    for pop in range(1, 11):
        part = horses[horses["pop12"] == pop]
        rows.append([f"{pop}番人気", f"{len(part):,}", common.pct(part["won"].mean()), common.pct(part["top3"].mean()),
                     common.pct(part["win_pay"].sum() / (100 * len(part))), common.pct(part["place_pay"].sum() / (100 * len(part))),
                     f"{part['odds12'].median():.1f}", f"{part['final_odds'].median():.1f}"])
    bands = [(1, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 10), (10, 20), (20, 50), (50, 1000)]
    band_rows = []
    for low, high in bands:
        part = horses[(horses["odds12"] >= low) & (horses["odds12"] < high)]
        band_rows.append([f"{low}〜{high}倍", f"{len(part):,}", common.pct(part["won"].mean()), common.pct(part["win_pay"].sum() / (100 * len(part))),
                          common.pct(part["place_pay"].sum() / (100 * len(part))), f"{(part['final_odds'] / part['odds12']).median():.2f}"])
    return "\n\n".join([
        common.table(["12分前の人気", "頭数", "勝率", "3着以内率", "単勝の回収率", "複勝の回収率", "12分前のオッズの中央", "確定オッズの中央"], rows),
        common.table(["12分前の単勝オッズ", "頭数", "勝率", "単勝の回収率", "複勝の回収率", "確定 ÷ 12分前 の中央"], band_rows)])


def main() -> None:
    common.lower_priority()
    horses, races, payouts = load()
    base = Rule()
    variants: list[tuple[str, Rule]] = [
        ("現行（11頭以上・支持70%未満・買う馬らしさ0.55・戻り1.0・1番人気を除く・消あり）", base),
        ("頭数: 9頭以上", replace(base, field_min=9)),
        ("頭数: 8頭以上", replace(base, field_min=8)),
        ("頭数: 制限なし", replace(base, field_min=1)),
        ("頭数: 10頭以下だけ", replace(base, field_min=1, field_max=10)),
        ("支持: 制限なし", replace(base, share_max=9.0)),
        ("支持: 70%以上だけ（堅いレース）", replace(base, share_max=9.0, share_min=0.70)),
        ("支持: 65%未満", replace(base, share_max=0.65)),
        ("支持: 75%未満", replace(base, share_max=0.75)),
        ("買う馬らしさ: 0.60", replace(base, likeness=0.60)),
        ("買う馬らしさ: 0.50", replace(base, likeness=0.50)),
        ("買う馬らしさ: 0.40", replace(base, likeness=0.40)),
        ("買う馬らしさ: 0.30", replace(base, likeness=0.30)),
        ("買う馬らしさ: 0.20", replace(base, likeness=0.20)),
        ("買う馬らしさ: 線なし", replace(base, likeness=-1.0)),
        ("戻りの見込み: 1.1", replace(base, payback=1.1)),
        ("戻りの見込み: 0.9", replace(base, payback=0.9)),
        ("戻りの見込み: 線なし", replace(base, payback=-9.0)),
        ("1番人気も軸にしてよい", replace(base, head_pop_from=1)),
        ("消 を使わない", replace(base, use_danger=False)),
        ("○（近い相手）を勝つ確率1位に", replace(base, near_key="p1n")),
        ("○（近い相手）を見立ての3着以内1位に", replace(base, near_key="p3_thu")),
        ("○（近い相手）を買う馬らしさ2位に", replace(base, near_key="likeness")),
        ("軸を勝つ確率1位に（線は外す・1番人気を除く・荒れ条件は同じ）", replace(base, head_key="p1n", likeness=-1.0, payback=-9.0)),
        ("軸を勝つ確率1位に（線は外す・人気を問わない・荒れ条件は同じ）", replace(base, head_key="p1n", likeness=-1.0, payback=-9.0, head_pop_from=1)),
        ("軸を勝つ確率1位に（全レース・人気を問わない）", replace(base, head_key="p1n", likeness=-1.0, payback=-9.0, head_pop_from=1, field_min=1, share_max=9.0)),
        ("軸を3着以内の確率1位に（全レース・人気を問わない）", replace(base, head_key="p3", likeness=-1.0, payback=-9.0, head_pop_from=1, field_min=1, share_max=9.0)),
        ("全条件を外す（軸は現行と同じ決め方・全レース）", replace(base, field_min=1, share_max=9.0, likeness=-1.0, payback=-9.0)),
    ]
    rows, current = [], None
    for name, rule in variants:
        row, settled = line(name, horses, races, payouts, rule)
        rows.append(row)
        current = settled if current is None else current
    universe = settle.Universe(races)
    by_ticket = settle.by(current, "ticket").reset_index()
    ticket_rows = [[r["ticket"], int(r["点数"]), int(r["的中"]), common.pct(r["的中率"]), common.pct(r["回収率"])] for _, r in by_ticket.iterrows()]
    year = current["race_id"].str[:4]
    by_year = settle.by(current, year).reset_index()
    year_rows = [[r.iloc[0], int(r["レース"]), int(r["点数"]), int(r["的中"]), common.pct(r["回収率"])] for _, r in by_year.iterrows()]
    days = int(universe.days().size)
    text = "\n\n".join([
        "# 現行の決まりの再現と、条件を1つずつ変えたときの成績",
        f"- 期間: {FROM}〜{races['race_date'].max()}（{days} 開催日・{len(races):,} レース）。現行の2つの値（買う馬らしさ・戻りの見込み）が、前の期間だけで学んだ値になっている期間。",
        "- オッズと人気は締め切りの 12分前。払戻は確定。1点 100円。買い目は現行と同じ 10点（単勝・馬単・3連単3点・ワイド・馬連・3連複3点）。",
        "- **この期間は現行の線を選ぶのに使った期間そのもの。現行の成績は、線を選んだ分だけ高く出ている**（将来の見込みではない）。条件どうしの比べとして読む。",
        "## 1. 買い目が出ない理由（条件ごとの通りやすさ）", funnel(horses, base),
        "## 2. 条件を1つずつ変えたときの成績", common.table(HEAD, rows),
        "## 3. 現行の券種ごと・年ごと", common.table(["券種", "点数", "的中", "的中率", "回収率"], ticket_rows), common.table(["年", "レース", "点数", "的中", "回収率"], year_rows),
        "## 4. 印の付け方ごとの成績（全レースに1頭ずつ付けたとき）", marks_section(horses),
        "## 5. 人気ごと・オッズ帯ごとの素の成績（何も選ばずに買ったとき）", popularity_section(horses),
    ])
    OUT.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"書きました: {OUT}")


if __name__ == "__main__":
    main()
