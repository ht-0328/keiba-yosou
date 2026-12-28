"""「作る」の回収率が高すぎる理由のうち、試した形の数と偶然で説明できる分を見積もる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k04_best_of_many.py" 数える 基本の形|期待値の高い組|2頭軸|混ぜ方|選んだ形
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k04_best_of_many.py" まとめる

買い目は本物のまま、レースの着順だけを次の2通りで作り直して、払戻はそのレースの確定オッズで払う（400 回）。
- 人気の入れ替え: 同じ期間の、頭数の近い別のレースの「1〜3着の人気」を当てはめる。予想の力が無くて、人気なりに決まる世界。
- 予想どおり: 予想の確率のとおりに決まる世界（予想が完全に正しいときの、いちばん甘い見込み）。
形ごとの回収率の表を保存し、「まとめる」で、いちばん良い形の回収率の分布と、選んだ形の位置を出す。確定オッズは払戻にだけ使う。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import forms  # noqa: E402
import k07_forms  # noqa: E402
import k10_portfolio  # noqa: E402
import k13_pair  # noqa: E402
import k14_mix  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import setup_race  # noqa: E402
import strategy  # noqa: E402

RUNS, SEED = 400, 1228
WORLDS = ("人気の入れ替え", "予想どおり")
OUT = replay.base.REPORTS / "audit" / "data"
#: 監査の相手の報告の回収率（成績の実値なので reports/ に置く）。
SAID = json.loads((replay.base.REPORTS / "audit" / "高知の報告の値.json").read_text(encoding="utf-8"))
TICKETS = ("単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単")


def makers(family: str) -> dict[str, object]:
    """形の名前 → 買い目を作る関数。"""
    if family == "基本の形":
        out = {f"3連単|{name}": lambda v, g=form: forms.bets(v, "3連単", g(v)) for name, form in k07_forms.trifecta_forms().items()}
        return out | {f"{ticket}|{name}": lambda v, t=ticket, g=form: forms.bets(v, t, g(v)) for (ticket, name), form in k07_forms.other_forms().items()}
    if family == "期待値の高い組":
        return {"|".join(key): form for key, form in k10_portfolio.plans().items()}
    if family == "混ぜ方":
        return {name: lambda v, p=plan: strategy.bets_of(v, p)[0] for name, plan in k14_mix.plans().items()}
    if family == "2頭軸":
        return {f"{mate}|{count}": (low, high, by, count) for mate, (low, high, by) in k13_pair.MATES.items() for count in (3, 5, 7, 12)}
    return {f"C の区切り {low:g}": lambda v, e=low: stepped(v, e) for low in (0.045, 0.035, 0.04, 0.05, 0.055, 0.06)}


def stepped(view, low: float) -> list:
    _, favorite, cheap, others = strategy.bets_of(view, strategy.PLANS[3000])
    return strategy.bets_of(view, strategy.PLANS[1000 if strategy.hit_chance(view, cheap, favorite, others) < low else 3000])[0]


def bets_by_form(family: str, view) -> dict[str, list]:
    if family != "2頭軸":
        return {name: make(view) for name, make in makers_cache[family].items()}
    out = {}
    for name, (low, high, by, count) in makers_cache[family].items():
        for (ticket, shape), combos in k13_pair.shapes(view, view.favorite, k13_pair.cheap(view, low, high, by), count).items():
            out[f"{ticket}|{shape}|{name}"] = forms.bets(view, ticket, combos)
    return out


makers_cache: dict[str, dict] = {}


def final_odds(races: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """券種 → レース → （a・b・c・オッズ）の行列。"""
    out = {}
    for ticket in TICKETS:
        table = pd.read_parquet(replay.base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", races)])
        out[ticket] = {race: part[["a", "b", "c", "odds"]].fillna(0).to_numpy(dtype=float) for race, part in table.groupby("race_id")}
    return out


def outcomes(views: list, places: dict[str, tuple[int, int, int]], period: dict[str, str]) -> dict[str, dict[str, np.ndarray]]:
    """世界 → レース → 1〜3着の馬の位置（最初の1行は本当の着順）。"""
    rng, out = np.random.default_rng(SEED), {world: {} for world in WORLDS}
    ranks = {view.race_id: tuple(int(view.rank[at]) for at in places[view.race_id]) for view in views if view.race_id in places}
    sizes = {view.race_id: len(view.numbers) for view in views}
    for view in views:
        race, count = view.race_id, len(view.numbers)
        if race not in places:
            continue
        near = [ranks[other] for other in ranks if period[other] == period[race] and abs(sizes[other] - count) <= 1 and max(ranks[other]) <= count]
        at_rank = np.argsort(view.rank)          # 人気（1から）→ 馬の位置
        swapped = at_rank[np.array(near)[rng.integers(0, len(near), RUNS)] - 1]
        flat = view.order.ravel()
        drawn = np.column_stack(np.unravel_index(rng.choice(len(flat), RUNS, p=flat / flat.sum()), view.order.shape))
        true = np.array([places[race]])
        out[WORLDS[0]][race], out[WORLDS[1]][race] = np.vstack([true, swapped]), np.vstack([true, drawn])
    return out


def back(view, bets: list, prices: dict[str, dict[int, float]], finish: np.ndarray) -> np.ndarray:
    """着順（RUNS＋1 通り）ごとの払戻の円。"""
    count, total = len(view.numbers), np.zeros(len(finish))
    at = {int(number): index for index, number in enumerate(view.numbers)}
    i, j, k = finish.T
    ordered = np.sort(finish, axis=1)
    codes = {"単勝": [i], "複勝": [i, j, *([k] if count >= 8 else [])], "馬単": [i * count + j], "馬連": [np.minimum(i, j) * count + np.maximum(i, j)],
             "ワイド": [np.minimum(x, y) * count + np.maximum(x, y) for x, y in ((i, j), (i, k), (j, k))], "3連複": [(ordered[:, 0] * count + ordered[:, 1]) * count + ordered[:, 2]], "3連単": [(i * count + j) * count + k]}
    tables = {}
    for ticket, a, b, c, yen in bets:
        code = 0
        for number in (a, b, c):
            if number:
                code = code * count + at[number]
        tables.setdefault(ticket, np.zeros(count ** replay.base.SIZE[ticket]))[code] += yen / 100 * prices[ticket].get(code, 0.0) * 100
    for ticket, table in tables.items():
        for code in codes[ticket]:
            total += table[code]
    return total


def coded(view, rows: dict[str, np.ndarray]) -> dict[str, dict[int, float]]:
    count, at = len(view.numbers), {int(number): index for index, number in enumerate(view.numbers)}
    out = {}
    for ticket, table in rows.items():
        size, found = replay.base.SIZE[ticket], {}
        for *combo, odds in table:
            spots = [at.get(int(number)) for number in combo[:size]]
            if None not in spots:
                spots = sorted(spots) if ticket in replay.base.UNORDERED else spots
                code = 0
                for spot in spots:
                    code = code * count + spot
                found[code] = odds
        out[ticket] = found
    return out


def count(family: str) -> None:
    makers_cache[family] = makers(family) if family != "2頭軸" else makers("2頭軸")
    lab = setup_race.Lab(14)
    live = lab.races[lab.races["source"] == market.LIVE]
    views = [view for view in lab.views("本命") if view.race_id in live.index]
    top = lab.book.payouts[(lab.book.payouts["ticket"] == "3連単") & (lab.book.payouts["a"] > 0)].drop_duplicates("race_id").set_index("race_id")
    places = {}
    for view in views:
        at = {int(number): index for index, number in enumerate(view.numbers)}
        if view.race_id in top.index and all(int(top.at[view.race_id, name]) in at for name in "abc"):
            places[view.race_id] = tuple(at[int(top.at[view.race_id, name])] for name in "abc")
    finish, rows = outcomes(views, places, live["period"].to_dict()), final_odds(list(live.index))
    totals: dict[tuple, np.ndarray] = {}
    for view in views:
        race = view.race_id
        if race not in places:
            continue
        prices = coded(view, {ticket: rows[ticket].get(race, np.empty((0, 4))) for ticket in TICKETS})
        for name, bets in bets_by_form(family, view).items():
            bets = [bet for bet in bets if bet[0] in view.sold]
            key = (name, live.at[race, "period"])
            found = totals.setdefault(key, np.zeros(1 + 2 * (RUNS + 1)))
            found[0] += sum(bet[4] for bet in bets)
            for at, world in enumerate(WORLDS):
                found[1 + at * (RUNS + 1):1 + (at + 1) * (RUNS + 1)] += back(view, bets, prices, finish[world][race])
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame([{"族": family, "形": name, "期間": period, **{str(at): value for at, value in enumerate(values)}} for (name, period), values in totals.items()])
    table.to_parquet(OUT / f"best-{family}.parquet", index=False)
    print(f"{family}: 形 {table['形'].nunique()}・数えたレース {len(places)}（着順を引けないレース {len(views) - len(places)}）", flush=True)


def summary() -> None:
    whole = pd.concat([pd.read_parquet(path) for path in sorted(OUT.glob("best-*.parquet"))], ignore_index=True)
    values = whole[[str(at) for at in range(1 + 2 * (RUNS + 1))]].to_numpy()
    rate = values[:, 1:] / values[:, :1]
    make, choose = [(whole["期間"] == name).to_numpy() for name in ("作る", "選ぶ")]
    names = whole.loc[make, "形"].tolist()
    chosen = names.index("C の区切り 0.045")
    print("形", len(names), "確かめ: 選んだ形の本当の着順での回収率 作る", round(rate[make][chosen, 0], 3), "選ぶ", round(rate[choose][whole.loc[choose, "形"].tolist().index("C の区切り 0.045"), 0], 3))
    print("本当の着順で、作るの回収率が選んだ形より高い形", int((rate[make][:, 0] > rate[make][chosen, 0]).sum()), "いちばん高い形", round(rate[make][:, 0].max(), 3))
    family = whole.loc[make, "族"].to_numpy()
    near = np.isin(family, ["2頭軸", "混ぜ方", "選んだ形"])
    for at, world in enumerate(WORLDS):
        sims = rate[make][:, 1 + at * (RUNS + 1):(at + 1) * (RUNS + 1)]
        after = rate[choose][:, 1 + at * (RUNS + 1):(at + 1) * (RUNS + 1)]
        for title, mask in {"全部の形": np.ones(len(names), bool), "2頭軸とその混ぜ方": near}.items():
            best = sims[mask].max(axis=0)
            winner = sims[mask].argmax(axis=0)
            order = {name: i for i, name in enumerate(whole.loc[choose, "形"])}
            rows = [order[name] for name in np.array(names)[mask][winner]]
            next_rate = after[rows, np.arange(RUNS)]
            own = sims[mask].mean(axis=1)[winner]
            print(f"{world}・{title} {mask.sum()}: 作るのいちばん良い形 中央 {np.median(best):.3f}（5〜95% {np.quantile(best, .05):.3f}〜{np.quantile(best, .95):.3f}）・報告の値以上になる割合 {(best >= SAID['作る']).mean():.3f}・その形の本当の実力 {own.mean():.3f}・水増し {np.mean(best - own):.3f}・選ぶでの回収率 平均 {next_rate.mean():.3f}")
        place = int((rate[make][:, 0] > rate[make][chosen, 0]).sum())          # 選んだ形より良い形の数。同じ順位の形が、偶然だけでどこまで行くか
        same = np.sort(sims, axis=0)[::-1][place]
        print(f"{world}・全部の形の中で {place + 1} 番目の形: 中央 {np.median(same):.3f}・報告の値以上 {(same >= SAID['作る']).mean():.3f}")
        for title in ("混ぜ方", "2頭軸"):
            for period, table, real in (("作る", sims, rate[make]), ("選ぶ", after, rate[choose])):
                part = (whole.loc[make if period == "作る" else choose, "族"] == title).to_numpy()
                mean, actual = table[part].mean(axis=0), real[part, 0].mean()
                print(f"{world}・{title}の全部の形の平均・{period}: 本当 {actual:.3f}・この世界 平均 {mean.mean():.3f}（ばらつき {mean.std():.3f}）・本当より高い割合 {(mean >= actual).mean():.3f}")
        one, two = sims[chosen], after[whole.loc[choose, "形"].tolist().index("C の区切り 0.045")]
        gap = one - two
        print(f"{world}・選んだ形だけ: 作る 平均 {one.mean():.3f}（ばらつき {one.std():.3f}・5〜95% {np.quantile(one, .05):.3f}〜{np.quantile(one, .95):.3f}）・報告の値以上 {(one >= SAID['作る']).mean():.3f}／選ぶ 平均 {two.mean():.3f}（ばらつき {two.std():.3f}）・報告の値以上 {(two >= SAID['選ぶ']).mean():.3f}・差が報告の差以上 {(gap >= SAID['作る'] - SAID['選ぶ']).mean():.3f}", flush=True)


if __name__ == "__main__":
    count(sys.argv[2]) if sys.argv[1] == "数える" else summary()
