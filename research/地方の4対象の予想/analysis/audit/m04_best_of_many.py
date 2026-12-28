"""ばんえいの回収率の高さのうち、試した形の数と偶然で説明できる分を見積もる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m04_best_of_many.py" 集める     … 試した形の買い目を、もとの探索のコードから作り直して集める
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m04_best_of_many.py" 世界       … 着順を作り直し、買い目ごとの払戻の表を作る
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m04_best_of_many.py" まとめる

買い目は本物のまま、着順だけを 400 回作り直し、払戻はそのレースの確定オッズで払う。
- 確定オッズどおり: 確定の3連単のオッズが示す確率で決まる世界（予想に力が無い。どの組を買っても払戻率に寄る）。
- 人気の入れ替え: 同じ期間の、頭数の近い別のレースの「1〜3着の人気」を当てはめる（人気なりに決まる世界）。
- 予想どおり: 使う形と使わない形を半分ずつ混ぜた予想の確率で決まる世界（予想がちょうど正しい）。
- 半分正しい: レースごとに半々で、確定オッズどおりか予想どおりに決まる世界（予想と市場のちょうど真ん中が正しい）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import n10_search  # noqa: E402
import n11_portfolio  # noqa: E402
import n15_rates  # noqa: E402
import n20_switch  # noqa: E402
import n21_plans  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import trial  # noqa: E402
from scipy import sparse  # noqa: E402
from winning import winners  # noqa: E402

RUNS, SEED = 400, 1228
WORLDS = ("確定オッズどおり", "人気の入れ替え", "予想どおり")
HALF = "半分正しい"
OUT = replay.base.REPORTS / "audit" / "data"
KEYS = ["race_id", "ticket", "a", "b", "c"]
CHOSEN = "決めた形"
TICKETS = ("単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単")
GONE = (1, 2, 3)


def collect() -> None:
    """もとの探索のコードを、記録の代わりに買い目を集める形で流す（試した方式.csv には書かない）。"""
    kept: list[pd.DataFrame] = []

    def record(form: str, bets: pd.DataFrame, note: str = "", show: bool = True) -> list[dict]:
        part = bets[bets["back"].notna() & bets["ticket"].isin(TICKETS)]
        kept.append(part[[*KEYS, "back"]].assign(form=form, stake=part["stake"] if "stake" in part else 100.0))
        return [{"期間": period, "購入率": 0.0, "平均点数": 0.0, "的中率": 0.0, "回収率": 0.0, "上位5件を除く": 0.0} for period in replay.PERIODS]

    trial.record = record
    for module, *args in ((n15_rates, "main-mix", "main-seen"), (n20_switch, "main-mix", "main-mix"), (n11_portfolio, "main-mix"), (n11_portfolio, "main-seen"), (n10_search, "main-mix", "券種"), (n21_plans,)):
        sys.argv = [module.__name__, *args]
        module.main()
        print(module.__name__, len(kept), flush=True)
    cand = pd.read_parquet(replay.runs.DATA / "cand-main-mix.parquet", columns=[*KEYS, "back"])
    record(CHOSEN, replay.saved()[[*KEYS, "stake"]].merge(cand.astype({"a": int, "b": int, "c": int}), on=KEYS))
    table = pd.concat(kept, ignore_index=True).astype({"a": "int16", "b": "int16", "c": "int16", "form": "category", "ticket": "category"})
    OUT.mkdir(exist_ok=True)
    table.to_parquet(OUT / "ばんえい-形の買い目.parquet", index=False)
    print("形", table["form"].nunique(), "行", len(table))


def finals(races: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for ticket in TICKETS:
        table = pd.read_parquet(replay.base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", races)]).fillna(0)
        out[ticket] = {race: part[["a", "b", "c", "odds"]].to_numpy(dtype=float) for race, part in table.groupby("race_id")}
    return out


def drawn(order: np.ndarray, numbers: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    flat = order.ravel()
    return numbers[np.column_stack(np.unravel_index(rng.choice(len(flat), count, p=flat / flat.sum()), order.shape))]


def worlds() -> None:
    bets = pd.read_parquet(OUT / "ばんえい-形の買い目.parquet", columns=KEYS).drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    bets["code"] = bets["a"].astype(int) * 10000 + bets["b"].astype(int) * 100 + bets["c"].astype(int)
    seen, blind = [pd.read_parquet(replay.runs.DATA / f"main-{name}-horses.parquet") for name in ("seen", "blind")]
    seen, blind = [dict(tuple(table[~table["abnormal"].isin(GONE)].groupby("race_id"))) for table in (seen, blind)]
    price, rng = finals(list(bets["race_id"].unique())), np.random.default_rng(SEED)
    ranks = {race: tuple(part.sort_values("place").loc[lambda t: t["abnormal"] == 0].head(3)["win"].index.map(part["win"].rank(method="first")).astype(int)) for race, part in seen.items()}
    period = {race: "作る" if race < "20250701" else "選ぶ" for race in seen}
    pools = {(name, heads): np.array([rank for race, rank in ranks.items() if period[race] == name and abs(len(seen[race]) - heads) <= 1 and len(rank) == 3 and max(rank) <= heads]) for name in replay.PERIODS for heads in range(4, 11)}
    parts = {world: [] for world in WORLDS}
    for race, rows in bets.groupby("race_id", sort=False):
        horses = seen[race]
        numbers = horses["horse_no"].to_numpy(dtype=int)
        trifecta = price["3連単"][race]
        likely = 1 / trifecta[:, 3]
        half = rng.random(RUNS) < 0.5
        by_rank = numbers[np.argsort(horses["win"].rank(method="first").to_numpy())]
        pool = pools[period[race], len(numbers)]
        mine = [drawn(replay.stage2.order_of(some[race]), some[race]["horse_no"].to_numpy(dtype=int), RUNS, rng) for some in (seen, blind)]
        finish = {WORLDS[0]: trifecta[rng.choice(len(trifecta), RUNS, p=likely / likely.sum()), :3].astype(int), WORLDS[1]: by_rank[pool[rng.integers(0, len(pool), RUNS)] - 1], WORLDS[2]: np.where(half[:, None], mine[0], mine[1])}
        for ticket, group in rows.groupby("ticket", observed=True):
            table = price[ticket].get(race, np.empty((0, 4)))
            paid = dict(zip((table[:, 0] * 10000 + table[:, 1] * 100 + table[:, 2]).astype(int), table[:, 3]))
            code = group["code"].to_numpy()
            worth = np.array([paid.get(int(value), 0.0) for value in code])
            for world, places in finish.items():
                hit = sum((code[:, None] == won[None, :]).astype(np.int8) for won in winners(places, ticket, len(numbers)))
                row, run = np.nonzero(hit)
                parts[world].append(np.column_stack([group.index.to_numpy()[row], run, worth[row]]))
    for world, found in parts.items():
        found = np.vstack(found)
        sparse.save_npz(OUT / f"ばんえい-払戻-{world}.npz", sparse.csr_matrix((found[:, 2].astype("float32"), (found[:, 0].astype(int), found[:, 1].astype(int))), shape=(len(bets), RUNS)))
    bets.to_parquet(OUT / "ばんえい-組.parquet", index=False)
    print("組", len(bets), flush=True)


def paid_in(world: str, keys: pd.DataFrame) -> sparse.csr_matrix:
    """買い目 × 回数の払戻の表。"""
    if world != HALF:
        return sparse.load_npz(OUT / f"ばんえい-払戻-{world}.npz")
    races = pd.factorize(keys["race_id"])[0]
    pick = np.random.default_rng(SEED).random((races.max() + 1, RUNS)) < 0.5
    parts = []
    for world, wanted in ((WORLDS[0], False), (WORLDS[2], True)):
        table = paid_in(world, keys).tocoo()
        keep = pick[races[table.row], table.col] == wanted
        parts.append(sparse.csr_matrix((table.data[keep], (table.row[keep], table.col[keep])), shape=table.shape))
    return parts[0] + parts[1]


def summary() -> None:
    whole, keys = pd.read_parquet(OUT / "ばんえい-形の買い目.parquet"), pd.read_parquet(OUT / "ばんえい-組.parquet").reset_index(names="row")
    whole["row"] = whole[KEYS].merge(keys[[*KEYS, "row"]], on=KEYS, how="left")["row"].to_numpy()
    whole["period"] = np.where(whole["race_id"] < "20250701", "作る", "選ぶ")
    names = list(whole["form"].cat.categories)
    chosen, tables = names.index(CHOSEN), {}
    for period in replay.PERIODS:
        part = whole[whole["period"] == period]
        stake = sparse.csr_matrix((part["stake"], (part["form"].cat.codes, part["row"])), shape=(len(names), len(keys)))
        total = np.asarray(stake.sum(axis=1)).ravel()
        real = np.bincount(part["form"].cat.codes, part["stake"] * part["back"], len(names)) / total
        races = part.groupby("form", observed=False)["race_id"].nunique().to_numpy()
        tables[period] = real, races, {world: (stake @ paid_in(world, keys)).toarray() / total[:, None] for world in (*WORLDS, HALF)}
    real, later = tables["作る"][0], tables["選ぶ"][0]
    enough = tables["作る"][1] >= 0.1 * 2496          # 購入率がおよそ 10% より上の形だけ（ほんの少ししか買わない形の大当たりを入れない）
    print(f"形 {len(names)}（購入率 10% 以上 {enough.sum()}）・決めた形の本当の回収率 作る {real[chosen]:.3f} 選ぶ {later[chosen]:.3f}・作るで上から {int((real[enough] > real[chosen]).sum()) + 1} 番目")
    print(f"本当の平均（購入率 10% 以上の形）: 作る {real[enough].mean():.3f} 選ぶ {later[enough].mean():.3f}・順位の相関 {pd.Series(real[enough]).corr(pd.Series(later[enough]), 'spearman'):+.2f}")
    place = int((real[enough] > real[chosen]).sum())
    for world in (*WORLDS, HALF):
        first, second = tables["作る"][2][world], tables["選ぶ"][2][world]
        one, two, best = first[chosen], second[chosen], first[enough].max(axis=0)
        same = np.sort(first[enough], axis=0)[::-1][place]
        winner = np.flatnonzero(enough)[first[enough].argmax(axis=0)]
        print(f"{world}: 決めた形 作る {one.mean():.3f}（{np.quantile(one, .05):.3f}〜{np.quantile(one, .95):.3f}）・本当以上 {(one >= real[chosen]).mean():.3f}／選ぶ {two.mean():.3f}（{np.quantile(two, .05):.3f}〜{np.quantile(two, .95):.3f}）・本当以上 {(two >= later[chosen]).mean():.3f}・本当以下 {(two <= later[chosen]).mean():.3f}")
        print(f"   いちばん良い形の作る 中央 {np.median(best):.3f}（{np.quantile(best, .05):.3f}〜{np.quantile(best, .95):.3f}）・決めた形の本当以上 {(best >= real[chosen]).mean():.3f}／{place + 1} 番目の形 中央 {np.median(same):.3f}・本当以上 {(same >= real[chosen]).mean():.3f}／いちばん良い形の水増し {np.mean(best - first.mean(axis=1)[winner]):.3f}・その形の選ぶ {np.mean(second[winner, np.arange(RUNS)]):.3f}"
              f"／全部の形の平均 作る {first[enough].mean():.3f}（本当以上 {(first[enough].mean(axis=0) >= real[enough].mean()).mean():.3f}）選ぶ {second[enough].mean():.3f}（本当以上 {(second[enough].mean(axis=0) >= later[enough].mean()).mean():.3f}）"
              f"／{place + 1} 番目の形の水増し {np.mean(same - first[enough].mean(axis=1)[np.argsort(-first[enough], axis=0)[place]]):.3f}・決めた形の作る−選ぶが本当以上 {((one - two) >= real[chosen] - later[chosen]).mean():.3f}", flush=True)


if __name__ == "__main__":
    {"集める": collect, "世界": worlds, "まとめる": summary}[sys.argv[1]]()
