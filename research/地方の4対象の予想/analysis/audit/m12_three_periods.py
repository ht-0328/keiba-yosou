"""ばんえいの作る・選ぶ・最後を並べて、予想の力・当たりの数・払戻の出方・実力の見込みを比べる（m10 のあとに流す）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m12_three_periods.py"

- 買う時刻の市場: 発走 14 分前の単勝の割合を、券種ごとの「世間の買い方」の部品に通して出した、組の当たる確率。
- 締め切りの市場: 払戻率 ÷ その組の確定オッズ。
- 実力の見積もり: 本当の確率 = 締め切りの市場 + w ×（予想 − 締め切りの市場）と置き、当たり外れから w を最尤で決めて、確定オッズを掛ける。大きな配当が当たったかどうかに、回収率そのものほど左右されない。
- 確定オッズの表は、2026-11-23 から実際の確定より低い値が混ざる（m13）。その日からは、確定オッズを使う数え方に入れない。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import candidates  # noqa: E402
import m04_best_of_many as many  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import opened  # noqa: E402
import pandas as pd  # noqa: E402
import tickets  # noqa: E402
from winning import winners  # noqa: E402

base, KEYS = replay.base, ["race_id", "ticket", "a", "b", "c"]
OUT = base.REPORTS / "audit" / "data"
PERIODS, UNSEEN, FIRST, UNSOUND = ("作る", "選ぶ", "最後"), "20261124", "20260401", "20261123"
BOOT, SEED = 2000, 1228
GROUPS = {"作る": ["作る"], "選ぶ": ["選ぶ"], "最後": ["最後"], "選ぶ＋最後": ["選ぶ", "最後"], "3つ全部": list(PERIODS)}


def period_of(races: pd.Series) -> np.ndarray:
    return np.select([races < "20250701", races < FIRST], ["作る", "選ぶ"], "最後")


def horse_table() -> pd.DataFrame:
    old, dark = [pd.read_parquet(replay.runs.DATA / f"main-{name}-horses.parquet") for name in ("seen", "blind")]
    old = old.merge(dark[["race_id", "horse_no", "p"]].rename(columns={"p": "p_blind"}), on=["race_id", "horse_no"])
    new = pd.read_parquet(OUT / "ばんえい-最後-horses.parquet")
    table = pd.concat([old, new[new["race_id"] >= FIRST]], ignore_index=True)
    table["live"] = 1 / table["win"] / (1 / table["win"]).groupby(table["race_id"]).transform("sum")
    return table.assign(period=period_of(table["race_id"]))


def bet_table(horses: pd.DataFrame) -> pd.DataFrame:
    saved = pd.concat([pd.read_parquet(base.DATA / f"bets-{base.BANEI}-{name}-K{replay.MINUTES}.parquet") for name in PERIODS], ignore_index=True)
    races = list(saved["race_id"].unique())
    old = pd.read_parquet(replay.runs.DATA / "cand-main-mix.parquet", filters=[("race_id", "in", races)])
    new = pd.read_parquet(OUT / "ばんえい-最後-cand.parquet", filters=[("race_id", "in", races)])
    cand = pd.concat([old[old["race_id"] < FIRST], new])[[*KEYS, "p", "ev", "odds_hat", "back"]].astype({"a": int, "b": int, "c": int})
    finals = pd.concat([pd.read_parquet(base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", races)]).assign(ticket=ticket) for ticket in saved["ticket"].unique()])
    finals[["a", "b", "c"]] = finals[["a", "b", "c"]].fillna(0).astype(int)
    out = saved.merge(cand, on=KEYS, how="left", validate="one_to_one").merge(finals.rename(columns={"odds": "final"}), on=KEYS, how="left").merge(crowd_now(horses[horses["race_id"].isin(races)]), on=KEYS, how="left")
    single = horses[["race_id", "horse_no", "win"]].rename(columns={"horse_no": "a", "win": "seen_win"})
    out = out.merge(single, on=["race_id", "a"], how="left")
    out["final"] = out["final"].where(out["race_id"] < UNSOUND)
    return out[out["back"].notna()].assign(hit=lambda t: t["back"] > 0, close=lambda t: t["ticket"].map(market.RATE) / t["final"], period=lambda t: period_of(t["race_id"]))


def crowd_now(horses: pd.DataFrame) -> pd.DataFrame:
    """買う時刻の単勝の割合から見た、単勝・馬連・3連複の組の当たる確率。"""
    parts, share = [], {}
    for race, part in horses.groupby("race_id", sort=False):
        numbers, live = part["horse_no"].to_numpy(dtype=int), part["live"].to_numpy(dtype=float)
        table = tickets.probabilities(market.harville(live), numbers, part["waku"].to_numpy(dtype=int), sold=["単勝", "馬連", "3連複"])
        parts.append(table.rename(columns={"p": "h"}).assign(race_id=race, heads=len(numbers)))
        share[race] = np.zeros(20)
        share[race][numbers] = live
    table, models = pd.concat(parts, ignore_index=True), candidates.pool_models()
    out = [table[table["ticket"] == "単勝"].assign(now=lambda t: t["h"])]
    for ticket in ("馬連", "3連複"):
        part = table[table["ticket"] == ticket].copy()
        guess = np.exp(models[ticket].predict(market.inputs(part, share, ticket)))
        part["now"] = guess / pd.Series(guess).groupby(part["race_id"].to_numpy()).transform("sum").to_numpy()
        out.append(part)
    return pd.concat(out)[[*KEYS, "now"]].fillna({"b": 0, "c": 0}).astype({"a": int, "b": int, "c": int})


def likelihood(horses: pd.DataFrame) -> None:
    """全レースで、勝った馬に付けていた確率の対数の平均（買ったかどうかに関係しない、予想の力の比べ）。"""
    whole = horses[horses.groupby("race_id")["won"].transform("sum") == 1].copy()
    whole["mix"] = (whole["p"] + whole["p_blind"]) / 2
    whole["shut"] = np.exp(whole["log_share"].fillna(-6))
    whole["shut"] /= whole.groupby("race_id")["shut"].transform("sum")
    whole["alone"] = np.exp(whole["a1"])
    whole["alone"] /= whole.groupby("race_id")["alone"].transform("sum")
    logs = np.log(whole.loc[whole["won"] == 1].set_index(["period", "race_id"])[["live", "shut", "alone", "p", "p_blind", "mix"]].clip(lower=1e-6))
    print("\n勝ち馬の対数尤度（買う時刻の市場・締め切りの市場・独自の予想だけ・使う形・使わない形・平均）")
    late = logs.xs("最後")
    whole = {**{name: logs.xs(name) for name in PERIODS}, "最後 11-23 まで": late[late.index < UNSEEN], "最後 11-24 から": late[late.index >= UNSEEN]}
    for period, part in whole.items():
        gap = {name: part[name] - part[other] for name, other in (("mix", "shut"), ("p", "live"), ("alone", "live"))}
        print(period, len(part), part.mean().round(4).to_dict(), "平均−締め切り", f"{gap['mix'].mean():+.4f}±{gap['mix'].sem():.4f}", "使う形−買う時刻", f"{gap['p'].mean():+.4f}±{gap['p'].sem():.4f}", "独自−買う時刻", f"{gap['alone'].mean():+.4f}±{gap['alone'].sem():.4f}")


def counts(bets: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)

    def line(part: pd.DataFrame) -> dict[str, object]:
        def text(name: str) -> str:
            sums = part[part[name].notna()].groupby("race_id")[["hit", name]].sum().to_numpy(dtype=float)
            if not len(sums):
                return "－"
            some = sums[rng.integers(0, len(sums), (BOOT, len(sums)))].sum(axis=1)
            return f"{sums[:, 0].sum() / sums[:, 1].sum():.2f}（{np.quantile(some[:, 0] / some[:, 1], .025):.2f}〜{np.quantile(some[:, 0] / some[:, 1], .975):.2f}）"

        return {"点": len(part), "当たり": int(part["hit"].sum()), "買う時刻の市場": round(part["now"].sum(), 1), "締め切りの市場": round(part["close"].sum(), 1), "予想": round(part["p"].sum(), 1), "比 買う時刻": text("now"), "比 締め切り": text("close"), "比 予想": text("p"), "回収率": round(part["back"].mean(), 3), "見込みの回収率": round(part["ev"].mean(), 3)}

    rows = {f"{period} {ticket}": line(part) for period in PERIODS for ticket, part in [("合計", bets[bets["period"] == period]), *bets[bets["period"] == period].groupby("ticket")]}
    last = bets[bets["period"] == "最後"]
    rows |= {"最後 11-23 まで": line(last[last["race_id"] < UNSEEN]), "最後 11-24 から": line(last[last["race_id"] >= UNSEEN])}
    table = pd.DataFrame(rows).T
    print("\n当たりの数の比（カッコは 95% の幅。レースを引き直して出した）\n" + table.to_string())
    table.to_csv(OUT / "ばんえい-3期間-当たり.csv", encoding="utf-8")


def payouts(bets: pd.DataFrame) -> None:
    """払戻 ÷ 買うときの見積もり。買った全部（確定オッズ）と、当たった分（払戻）。単勝は、買う時刻に見えていた単勝オッズとも比べる。"""
    print("\n払戻の出方")
    rows = {}
    for (period, ticket), part in bets.groupby(["period", "ticket"]):
        hit = part[part["hit"]]
        rows[f"{period} {ticket}"] = {"全部 確定÷見積もり 中央": (part["final"] / part["odds_hat"]).median(), "全部 平均どうし": part["final"].mean() / part.loc[part["final"].notna(), "odds_hat"].mean(), "当たり 件": len(hit), "当たり 払戻÷見積もり 中央": (hit["back"] / hit["odds_hat"]).median(),
                                      "当たり 平均どうし": hit["back"].mean() / hit["odds_hat"].mean(), "当たり 払戻の平均": hit["back"].mean() * 100, "当たり 払戻÷確定オッズ 最大のずれ": (hit["back"] / hit["final"] - 1).abs().max()}
        if ticket == "単勝":
            rows[f"{period} {ticket}"] |= {"全部 確定÷買う時刻": (part["final"] / part["seen_win"]).median(), "全部 平均どうし（買う時刻）": part["final"].mean() / part.loc[part["final"].notna(), "seen_win"].mean(), "当たり 払戻÷買う時刻 中央": (hit["back"] / hit["seen_win"]).median(), "当たり 平均どうし（買う時刻）": hit["back"].mean() / hit["seen_win"].mean()}
    print(pd.DataFrame(rows).T.loc[[f"{period} {ticket}" for ticket in ("単勝", "馬連", "3連複") for period in PERIODS]].round(3).T.to_string())
    big = bets[bets["hit"]].assign(rate=lambda t: t["back"] / t["odds_hat"])
    print("当たりのうち、払戻が見積もりの2倍より高い割合", big.groupby("period")["rate"].agg(lambda some: round(float((some > 2).mean()), 3)).to_dict(), "見積もりどおりの払戻だったときの回収率", {period: round(float((part["hit"] * part["odds_hat"]).mean()), 3) for period, part in bets.groupby("period")})


def drift(horses: pd.DataFrame) -> None:
    """買う時刻のオッズが、本当に締め切りの前のものか（確定に近すぎないか）と、発表の古さ。"""
    print("\n買う時刻の単勝の割合と確定の割合のずれ（対数の差の標準のずれ）")
    both = horses[horses["log_share"].notna()]
    shut = np.exp(both["log_share"])
    gap = np.log(both["live"]) - np.log(shut / shut.groupby(both["race_id"]).transform("sum"))
    print(gap.groupby(both["period"]).std().round(4).to_dict())
    for name in ("", "-最後"):
        raw = pd.read_parquet(base.DATA / f"raw-0B41{name}.parquet", columns=["race_id", "which", "minutes_before"])
        raw = raw[(raw["which"] == f"K{replay.MINUTES}") & (raw["race_id"].str[8:10] == "83") & (raw["race_id"] >= "20240101")]
        print(name or "作る・選ぶ", "発表は発走の何分前か", raw["minutes_before"].describe()[["count", "min", "50%", "max"]].to_dict())


def fitted(part: pd.DataFrame) -> tuple[float, float]:
    """（w の最尤, その w での回収率の見込み）。w は 0〜1.5。"""
    grid = np.linspace(0, 1.5, 151)
    q = np.clip(part["close"].to_numpy()[:, None] + grid * (part["p"] - part["close"]).to_numpy()[:, None], 1e-4, 0.999)
    hit = part["hit"].to_numpy()[:, None]
    best = int(np.where(hit, np.log(q), np.log1p(-q)).sum(axis=0).argmax())
    return float(grid[best]), float((q[:, best] * part["final"].to_numpy()).mean())


def strength(bets: pd.DataFrame) -> None:
    print("\n実力の見積もり（当たり外れから決めた w と、その回収率。カッコは開催日を引き直した 95% の幅）")
    rng = np.random.default_rng(SEED)
    known = bets[bets["final"].notna()].assign(day=lambda t: t["race_id"].str[:8])
    parts = {**{name: known[known["period"].isin(some)] for name, some in GROUPS.items()}, "2025-10〜2026-03": known[(known["race_id"] >= "20251001") & (known["race_id"] < FIRST)], "2025-10〜2026-11-22": known[known["race_id"] >= "20251001"]}
    for name, part in parts.items():
        days = {day: rows for day, rows in part.groupby("day")}
        names = list(days)
        draws = []
        for _ in range(300):
            some = pd.concat([days[names[at]] for at in rng.integers(0, len(names), len(names))])
            draws.append((*fitted(some), some["back"].mean()))
        w, rate, real = np.array(draws).T
        weight, value = fitted(part)
        width = lambda some: f"{np.quantile(some, .025):.2f}〜{np.quantile(some, .975):.2f}"
        print(f"{name}: 点 {len(part)}・本当の回収率 {part['back'].mean():.3f}（{width(real)}）・w {weight:.2f}（{width(w)}）・その w での回収率 {value:.3f}（{width(rate)}・標準のずれ {rate.std():.3f}）", flush=True)


def by_chance(horses: pd.DataFrame, bets: pd.DataFrame) -> None:
    """レースごとに、割合 w で予想どおり、残りは締め切りの市場どおりに決まる世界で、最後の買い目が本当の回収率に届く割合。"""
    last, runs = bets[(bets["period"] == "最後") & bets["final"].notna()], 4000
    price, rng = many.finals(list(last["race_id"].unique())), np.random.default_rng(SEED)
    fields = dict(tuple(horses[horses["race_id"].isin(set(last["race_id"]))].groupby("race_id")))
    totals = {weight: np.zeros(runs) for weight in (0.0, 0.33, 0.5, 0.75)}
    for race, rows in last.groupby("race_id"):
        trifecta, field = price["3連単"][race], fields[race]
        likely = 1 / trifecta[:, 3]
        shut = trifecta[rng.choice(len(trifecta), runs, p=likely / likely.sum()), :3].astype(int)
        mine, dice = many.drawn(replay.stage2.order_of(field), field["horse_no"].to_numpy(dtype=int), runs, rng), rng.random(runs)
        for weight, total in totals.items():
            places = np.where((dice < weight)[:, None], mine, shut)
            for ticket, code, odds in zip(rows["ticket"], rows["a"] * 10000 + rows["b"] * 100 + rows["c"], rows["final"]):
                total += (winners(places, ticket, len(field))[0] == code) * odds
    real = last["back"].mean()
    print(f"\n最後（{UNSOUND} より前。本当は {real:.3f}）を、作り物の世界と比べる")
    for weight, total in totals.items():
        rate = total / len(last)
        print(f"予想の正しい割合 {weight}: 平均 {rate.mean():.3f}（{np.quantile(rate, .025):.3f}〜{np.quantile(rate, .975):.3f}・最大 {rate.max():.3f}）・標準のずれ {rate.std():.3f}・本当以上 {(rate >= real).mean():.4f}・100% 以下 {(rate <= 1).mean():.3f}", flush=True)


def main() -> None:
    opened.confirm(base.BANEI)
    pd.set_option("display.width", 260)
    horses = horse_table()
    bets = bet_table(horses)
    likelihood(horses)
    counts(bets)
    payouts(bets)
    drift(horses)
    by_chance(horses, bets)
    strength(bets)


if __name__ == "__main__":
    main()
