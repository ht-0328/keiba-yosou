"""「馬単・3連単の確定オッズを使った参考の成績」が、買う時刻に見えるものだけで、4対象でどこまで再現できるか。

    uv run python "research/地方の4対象の予想/analysis/pools/c11_final_vs_live.py" 14

- 単勝1点（勝つ確率 5% 以上で、期待値がいちばん高い馬）を、期待値の高い順に 10%・20%・30% のレースで買う。線は「作る」で決め、「選ぶ」にもそのまま使う。
- 参考（買えない）: 確率も期待値も確定オッズから。材料を全部（確定の単勝が出発点）／それに馬単・3連単の確定オッズから読む強さを足したもの／市場だけ。
- 買う時刻（14・12 分前）: 材料（学びを移した予想）／それに複勝・枠連（・馬連）の差を足したもの／市場だけ。期待値は payout_hat（c02）。
- 足す重みは、参考は「作る」で、買う時刻は四半期ごとにそれより前だけで決める。ばんえいには材料の予想が無いので、市場だけを比べる。
- 交流重賞と高知ファイナルは、材料の予想が「選ぶ」の期間にしか無い。線と足す重みは、南関東の「作る」で決めたものを借りる。
出力: 確定と買う時刻の比べ-K<分>.csv・勝ち馬の当たり具合-K<分>.csv。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import c07_value as value  # noqa: E402
import common  # noqa: E402
import pool_deck  # noqa: E402
import pool_market  # noqa: E402
import pool_payout  # noqa: E402

SHARES, ENOUGH = (0.1, 0.2, 0.3), 300


def first_share(ticket: str, deck: pool_deck.Deck) -> np.ndarray:
    """馬単・3連単の確定オッズ → 1着の馬ごとの割合の合計（レース × 18）。"""
    table = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", columns=["race_id", "a", "odds"], filters=[("race_id", "in", list(deck.race_id))])
    out = np.zeros_like(deck.win)
    np.add.at(out, (pd.Index(deck.race_id).get_indexer(table["race_id"]), table["a"].to_numpy(int) - 1), 1.0 / table["odds"].to_numpy(float))
    out = np.where(np.isfinite(deck.final_win), out, 0.0)
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


def blend(deck: pool_deck.Deck, parts: list[np.ndarray], learn: np.ndarray, borrowed: dict[str, np.ndarray], name: str) -> np.ndarray:
    """確率の表をいくつか、log の足し算（レースの中の softmax）で合わせる。重みは learn のレースで決める。"""
    good = np.all([part > 0 for part in parts], axis=0)
    race, horse = np.nonzero(good)
    x = np.column_stack([np.log(part[race, horse]) for part in parts])
    won = (deck.finish[race, horse] == 1).astype(float)
    single = np.bincount(race, weights=won, minlength=len(deck.race_id)) == 1
    chosen = np.flatnonzero(single & learn)
    pick = np.isin(race, chosen)
    beta = fit.fit_share(x[pick], np.searchsorted(chosen, race[pick]), won[pick], np.ones(len(chosen))) if len(chosen) >= ENOUGH else borrowed[name]
    borrowed.setdefault(name, beta)
    out = np.zeros_like(deck.win)
    out[race, horse] = pool_payout.score(x, beta, race, len(deck.race_id))
    return out


def likelihood(deck: pool_deck.Deck, p: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """勝ち馬に付けた確率の log（勝ち馬が1頭でないレースと、確率の無いレースは NaN）。"""
    won = deck.finish == 1
    picked = np.where(won, p, 0.0).sum(axis=1)
    return np.where((won.sum(axis=1) == 1) & (picked > 0), np.log(np.clip(picked, 1e-12, None)), np.nan)[rows]


def one_bet(deck: pool_deck.Deck, p: np.ndarray, odds: np.ndarray, paid: np.ndarray, periods: dict[str, np.ndarray], borrowed: dict[tuple, float], name: str) -> list[dict]:
    """単勝1点の成績。線は「作る」の期待値の高い順で決める。"""
    ev = np.where(p >= 0.05, p * np.nan_to_num(odds), 0.0)
    best, top = ev.argmax(axis=1), ev.max(axis=1)
    back = paid[np.arange(len(p)), best]
    alive = np.isfinite(paid)          # 返還の馬だけ NaN
    out = []
    for share in SHARES:
        past = top[periods["作る"] & (top > 0)]
        line = np.quantile(past, 1 - share) if len(past) >= ENOUGH else borrowed[name, share]
        borrowed.setdefault((name, share), line)
        for period, inside in periods.items():
            keep = inside & (top >= line) & (top > 0) & alive[np.arange(len(p)), best]
            if keep.sum():
                out.append({"購入率の線": share, "期待値の線": line, "期間": period, **value.score(back[keep], np.flatnonzero(keep), deck.date[keep], int((inside & (top > 0)).sum()))})
    return out


def main() -> None:
    common.lower_priority()
    minutes = int(sys.argv[1])
    rows, fits, lines, weights = [], [], {}, {}
    for target in (base.SOUTH, base.BANEI, base.GRADED, base.KOCHI_FINAL):
        deck = pool_deck.load(target, minutes)
        periods = {name: (deck.date >= base.PERIODS[target][name][0]) & (deck.date < base.PERIODS[target][name][1]) for name in ("作る", "選ぶ")}
        saved = pool_market.table(target, minutes)
        live, market = value.grid_of(deck, saved, "p_live"), value.grid_of(deck, saved, "p_market")
        final = np.nan_to_num(1.0 / deck.final_win)
        final = final / np.clip(final.sum(axis=1, keepdims=True), 1e-12, None)
        exacta, trifecta = first_share("馬単", deck), first_share("3連単", deck)
        hats = pd.read_parquet(pool_paths.DATA / f"payout-{target}-K{minutes}-単勝.parquet").rename(columns={"a": "horse_no"})
        payout_hat, paid = value.grid_of(deck, hats, "payout_hat"), value.grid_of(deck, hats, "payout")
        paid = np.where(value.grid_of(deck, hats.assign(refund=hats["refund"].astype(float)), "refund") > 0, np.nan, paid)
        materials = value.materials(deck, minutes, live, market) if target != base.BANEI else None
        whole = {"買う時刻: 単勝だけ": (live, payout_hat), "買う時刻: 単勝・複勝・枠連（市場だけ）": (market, payout_hat)}
        if materials is not None:
            close = pd.read_parquet(common.DATA / f"transfer-K{pool_deck.OLD_MINUTES.get(minutes, minutes)}-b5.parquet", columns=["race_id", "horse_no", "p_close"], filters=[("race_id", "in", list(deck.race_id))])
            teacher = pd.read_parquet(common.DATA / "teacher-full.parquet", columns=["race_id", "horse_no", "pw"], filters=[("race_id", "in", list(deck.race_id))])
            pw = value.grid_of(deck, teacher, "pw")
            periods = {name: inside & (materials > 0).any(axis=1) for name, inside in periods.items()}
            whole |= {"買う時刻: 材料": (value.grid_of(deck, close, "p_close"), payout_hat), "買う時刻: 材料＋券種の差": (materials, payout_hat)}
        else:
            periods = {name: inside & (market > 0).any(axis=1) for name, inside in periods.items()}
        learn = periods["作る"]
        whole |= {"確定（参考）: 単勝だけ": (blend(deck, [final], learn, weights, "単勝"), deck.final_win), "確定（参考）: 単勝＋馬単＋3連単（市場だけ）": (blend(deck, [final, exacta, trifecta], learn, weights, "市場"), deck.final_win)}
        if materials is not None:
            whole |= {"確定（参考）: 材料": (pw, deck.final_win), "確定（参考）: 材料＋馬単＋3連単": (blend(deck, [pw, exacta, trifecta], learn, weights, "材料"), deck.final_win)}
        for name, (p, odds) in whole.items():
            rows += [{"対象": target, "予想": name, **row} for row in one_bet(deck, p, odds, paid, periods, lines, name)]
            for period, inside in periods.items():
                if not inside.any():
                    continue
                logs, start = likelihood(deck, p, inside), likelihood(deck, live, inside)
                both = np.isfinite(logs) & np.isfinite(start)
                gap = (logs - start)[both]
                fits.append({"対象": target, "予想": name, "期間": period, "レース": int(both.sum()), "対数尤度": logs[both].mean(), "買う時刻の単勝だけとの差": gap.mean(), "差÷標準誤差": gap.mean() / max(gap.std() / np.sqrt(len(gap)), 1e-12)})
        print(target, flush=True)
    pd.DataFrame(rows).to_csv(pool_paths.REPORT / f"確定と買う時刻の比べ-K{minutes}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fits).to_csv(pool_paths.REPORT / f"勝ち馬の当たり具合-K{minutes}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(fits).round(4).to_string())
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
