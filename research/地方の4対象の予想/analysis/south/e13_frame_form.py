"""券種の担当が決めた枠の形（枠連・期待値 1.2 以上・1レース 5 点まで・1点 100 円）を、形はそのままで、勝つ確率だけ自分の予想に入れ替えて数え直す。単勝の形と、両方を買う形も並べる。

- 枠の形は、券種の担当が 14 分前の「作る」だけで 48 通りから決めたもの（pools/c15_frame_bets.py）。ここでは線も点数も動かさない。払戻の見込み（payout_hat）と着順の表も、券種の担当の部品をそのまま使う。
- 単勝の形は、この比べの前から数えていた「期待値がいちばん高い1頭・期待値 1.10 以上」（e08_plans.py の「単勝1点 期待値1.10以上」）。こちらも動かさない。
- 「前の研究の予想」の行は、券種の担当の数字を再現できるかの確かめ。
    python e13_frame_form.py
出力は south/11-枠の形の数え直し.md と 試した方式.csv（分類「枠の形の数え直し」）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

sys.path.insert(0, str(setup.HERE.parent / "pools"))

import base  # noqa: E402
import bench  # noqa: E402
import board  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import c07_value as value  # noqa: E402
import c15_frame_bets as frames  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_order  # noqa: E402
import pool_paths  # noqa: E402
import pool_payout  # noqa: E402
import report  # noqa: E402
import terms  # noqa: E402

FORM, LINE, CAP = "枠連", 1.2, 5          # 券種の担当の形。動かさない
SINGLE_LINE = 1.10          # 自分の単勝の形。動かさない
MODELS = {"前の研究": "前の研究の予想", "all+south": "共通と南関東の平均", "all": "全場の共通", "south": "南関東の共通"}
SPANS = {name: setup.PERIODS[name] for name in setup.PERIODS}


def forecast(model: str, minutes: int) -> pd.DataFrame:
    """馬ごとの勝つ確率（race_id・horse_no・p_close）。"""
    if model == "前の研究":
        old = pool_deck.OLD_MINUTES.get(minutes, minutes)
        table = pd.read_parquet(common.DATA / f"transfer-K{old}-b5.parquet", columns=["race_id", "horse_no", "p_close"])
        return table[table["race_id"].isin(set(bench.races()["race_id"]))]
    return board.build(minutes, form=model)[["race_id", "horse_no", "p_close"]]


def mixed(deck: pool_deck.Deck, table: pd.DataFrame, live: np.ndarray, market: np.ndarray) -> np.ndarray:
    """勝つ確率に券種の間の差を足す。c07_value.materials と同じ計算で、もとの予想だけを引数にしたもの。"""
    close = value.grid_of(deck, table, "p_close")
    good = (close > 0) & (market > 0) & (live > 0)
    whole = good.sum(axis=1) == (market > 0).sum(axis=1)
    race, horse = np.nonzero(good & whole[:, None])
    x = np.column_stack([np.log(close[race, horse]), np.log(market[race, horse] / live[race, horse])])
    won = (deck.finish[race, horse] == 1).astype(float)
    single = np.bincount(race, weights=won, minlength=len(deck.race_id)) == 1
    quarter, out = np.array([pool_payout.quarter(date) for date in deck.date]), np.zeros_like(close)
    for first in fit.QUARTERS:
        rows = quarter[race] == first
        if not rows.any():
            continue
        chosen, beta = np.flatnonzero((deck.date < first) & single), np.array([1.0, 0.0])
        chosen = chosen[np.isin(chosen, race)]          # 予想のあるレースだけで重みを決める
        if len(chosen) >= 60:
            pick = np.isin(race, chosen)
            beta = fit.fit_share(x[pick], np.searchsorted(chosen, race[pick]), won[pick], np.ones(len(chosen)))
        out[race[rows], horse[rows]] = pool_payout.score(x[rows], beta, race[rows], len(deck.race_id))
    return out


def frame_bets(model: str, minutes: int, deck: pool_deck.Deck, payout: pd.DataFrame, live: np.ndarray, market: np.ndarray) -> pd.DataFrame:
    win = mixed(deck, forecast(model, minutes), live, market)
    table = payout[(win[payout["race"].to_numpy()] > 0).any(axis=1)].reset_index(drop=True)
    table["p"] = value.probability(FORM, table, win, deck, pool_order.powers()[setup.TARGET])
    table = table[table["p"] >= value.LOWEST_P[FORM]]
    return frames.choose(table.assign(ticket=FORM, value=table["p"] * table["payout_hat"]), FORM, LINE, CAP).drop(columns="value")


def single_bets(model: str, minutes: int) -> pd.DataFrame:
    path = setup.DATA / f"cands-K{15 if minutes == 14 else minutes}.parquet" if model == "前の研究" else terms.path(minutes, model)
    table = pd.read_parquet(path, columns=["race_id", "ticket", "a", "b", "p", "ev"])
    pool = table[(table["ticket"] == "単勝") & (table["p"] >= 0.01) & (table["ev"] >= SINGLE_LINE)]
    return pool.loc[pool.groupby("race_id")["ev"].idxmax()].assign(c=0, stake=100)[["race_id", "ticket", "a", "b", "c", "stake"]]


def races_of(period: str) -> pd.DataFrame:
    first, end = SPANS[period]
    races = pd.read_parquet(base.DATA / "races.parquet")
    return races[(races["target"] == setup.TARGET) & (races["date"] >= first) & (races["date"] < end)].reset_index(drop=True)


def day_width(result: report.Result, venue: str) -> tuple[float, float]:
    """1つの競馬場の回収率の 95% の幅（開催日ごとに再抽出）。"""
    info = result.races.set_index("race_id")["venue"].map(report.VENUE)
    part = result.settled[result.settled["race_id"].map(info) == venue]
    days = part.groupby("race_date")[["paid", "stake"]].sum()
    draws = np.random.default_rng(1227).integers(0, len(days), size=(2000, len(days)))
    back = days["paid"].to_numpy()[draws].sum(axis=1) / days["stake"].to_numpy()[draws].sum(axis=1).clip(min=1)
    return tuple(np.quantile(back, [0.025, 0.975]))


def main() -> None:
    common.lower_priority()
    book, races = money.Book.read(), {name: races_of(name) for name in SPANS}
    rows, quarters, venues, tried = [], [], [], []
    for minutes in (14, 12):
        deck, saved = pool_deck.load(setup.TARGET, minutes), pool_market.table(setup.TARGET, minutes)
        live, market = value.grid_of(deck, saved, "p_live"), value.grid_of(deck, saved, "p_market")
        payout = pd.read_parquet(pool_paths.DATA / f"payout-{setup.TARGET}-K{minutes}-{FORM}.parquet", columns=["race_id", "a", "b", "payout_hat"])
        payout["race"] = pd.Index(deck.race_id).get_indexer(payout["race_id"])
        payout = payout.sort_values("race", kind="stable").reset_index(drop=True)
        for model, title in MODELS.items():
            frame, single = frame_bets(model, minutes, deck, payout, live, market), single_bets(model, minutes)
            for what, bets in (("枠連", frame), ("単勝", single), ("枠連と単勝の両方", pd.concat([frame, single], ignore_index=True))):
                name, found = f"{title}・{what}", {}
                for period, part in races.items():
                    found[period] = report.evaluate(name, part, bets[bets["race_id"].isin(set(part["race_id"]))], book)
                    v = found[period].values
                    rows.append([str(minutes), title, what, period, f"{v['購入レース']:.0f}", common.pct(v["購入率"]), f"{v['平均点数']:.1f}", common.pct(v["レースの的中率"]), common.pct(v["回収率"]),
                                 f"{common.pct(v['95%の幅の下'], 0)}〜{common.pct(v['95%の幅の上'], 0)}", common.pct(v["払戻の上位5件を除いた回収率"])])
                    tried.append([f"K{minutes} {name}", period, v])
                    print(rows[-1], flush=True)
                by_quarter = pd.concat([item.slices["四半期"] for item in found.values()])["回収率"]
                quarters.append([str(minutes), title, what, *[common.pct(value_, 0) for value_ in by_quarter.sort_index()]])
                head = list(by_quarter.sort_index().index)
                cells = []
                for venue in setup.VENUES:
                    for item in found.values():
                        low, high = day_width(item, venue)
                        cells.append(f"{common.pct(item.slices['競馬場'].loc[venue, '回収率'], 0)}（{low * 100:.0f}〜{high * 100:.0f}）")
                venues.append([str(minutes), title, what, *cells])
    out = ["# 枠の形の数え直し（形はそのまま、予想だけ入れ替え）", "", f"枠連・期待値 {LINE} 以上・1レース {CAP} 点まで。単勝は期待値がいちばん高い1頭・{SINGLE_LINE:.2f} 以上。どちらも1点 100 円。", "",
           common.table(["分前", "予想", "買い方", "期間", "購入レース", "購入率", "平均点数", "的中率", "回収率", "95%の幅", "上位5件を除く"], rows), "",
           "## 四半期ごとの回収率", "", common.table(["分前", "予想", "買い方", *head], quarters), "",
           "## 競馬場ごとの回収率（かっこは開催日ごとに再抽出した 95% の幅）", "", common.table(["分前", "予想", "買い方", *[f"{venue} {name}" for venue in setup.VENUES for name in SPANS]], venues), ""]
    (setup.OUT / "11-枠の形の数え直し.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    save(tried)
    print("\n".join(out[7:]))


def save(tried: list) -> None:
    import csv

    with setup.TRIED.open(encoding="utf-8-sig", newline="") as handle:
        keep = [row for row in csv.reader(handle) if row[0] != "枠の形の数え直し"]
    keep += [["枠の形の数え直し", name, period, f"{v['購入レース']:.0f}", common.pct(v["購入率"]), common.pct(v["レースの的中率"]), common.pct(v["回収率"]), common.pct(v["95%の幅の下"], 0), common.pct(v["95%の幅の上"], 0),
              common.pct(v["払戻の上位5件を除いた回収率"]), "形は動かさず予想だけ入れ替え。money.py で精算"] for name, period, v in tried]
    with setup.TRIED.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(keep)


if __name__ == "__main__":
    sys.exit(main())
