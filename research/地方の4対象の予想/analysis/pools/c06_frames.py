"""同じ決着を、枠で買うのと馬番で買うのと、どちらが得か。

    uv run python "research/地方の4対象の予想/analysis/pools/c06_frames.py"

- 枠連 a-b は、枠 a の馬と枠 b の馬の馬連を全部買うのと同じ決着で当たる（1頭ずつの枠なら馬連1点と同じ。2頭の枠のゾロ目は、その2頭の馬連1点と同じ）。
  馬連を、どれが来ても払戻が同じになるように金額を分けて買ったときの倍率（合成オッズ = 1 ÷ Σ(1 ÷ オッズ)）と、枠連のオッズを比べる。
- 枠単と馬単も同じ。枠単のゾロ目は、同じ枠の2頭がどちらの順で来ても当たるので、馬連の合成と比べる。
- 選び方3つ: いつも馬番／いつも枠／高いほう。「高いほう」は、確定オッズを知っていた場合（参考）と、14 分前に見えているものからの見込み（c02 の odds_hat）で選んだ場合を分ける。払戻はどれも確定の値。
- 自分の買い目で枠の票が増えてオッズが下がる分（枠連・枠単は票が少ない）は、1点の金額ごとに別に数える。
- 帯は確定の馬番のオッズで切るので、安い帯では枠が実際より良く見える。買う時刻だけで決める比べは c16。
出力: 枠の研究.csv・枠の研究-自分の票の影響.csv（reports/地方の4対象の予想/pools/）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pool_paths  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402

BANDS = [0, 5, 10, 30, 100, 300, np.inf]
PAIRS = {"枠連": "馬連", "枠単": "馬単"}
MINUTES = 14
ODDS_FROM = "2019-01-01"
RATE = {"枠連": 0.745, "枠単": 0.747}


def frames_of(ids: set[str]) -> pd.DataFrame:
    table = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame", "final_win"])
    return table[table["race_id"].isin(ids) & (table["final_win"] > 0)][["race_id", "horse_no", "frame"]]


def by_frame(horses: pd.DataFrame, frames: pd.DataFrame, ordered: bool, columns: tuple[str, ...]) -> pd.DataFrame:
    """馬番の組の表を枠の組にまとめる。オッズの列は合成オッズ、``payout`` は当たった組の合成オッズ（外れは 0）。"""
    table = horses.merge(frames.rename(columns={"horse_no": "a", "frame": "fa"}), on=["race_id", "a"]).merge(frames.rename(columns={"horse_no": "b", "frame": "fb"}), on=["race_id", "b"])
    if ordered:
        table = table[table["fa"] != table["fb"]]
        low, high = table["fa"], table["fb"]
    else:
        low, high = np.minimum(table["fa"], table["fb"]), np.maximum(table["fa"], table["fb"])
    grouped = pd.DataFrame({"race_id": table["race_id"], "a": low, "b": high, "count": 1, "hit": (table["payout"] > 0).astype(int), **{name: 1.0 / table[name] for name in columns}}).groupby(["race_id", "a", "b"], as_index=False).sum()
    for name in columns:
        grouped[name] = 1.0 / grouped[name]
    return grouped


def paired(target: str, frame_ticket: str) -> pd.DataFrame:
    """枠の組ごとに、枠のオッズと、馬番で同じ決着を買う合成オッズを並べた表（2019 年〜。発走前の見込みは、あるレースだけ）。"""
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "date", "target"])
    races = races[(races["target"] == target) & (races["date"] >= ODDS_FROM) & (races["date"] < base.FINAL_FROM)]
    ids = set(races["race_id"])
    payouts = pd.read_parquet(base.DATA / "payouts.parquet", columns=["race_id", "ticket", "a", "b", "payout"])
    frames = frames_of(ids)

    def odds_and_hats(ticket: str) -> pd.DataFrame:
        table = pd.read_parquet(base.DATA / f"final-{ticket}.parquet", columns=["race_id", "a", "b", "odds"], filters=[("race_id", "in", list(ids))])
        pay = payouts[(payouts["ticket"] == ticket) & (payouts["a"] > 0)].drop(columns="ticket")
        table = table.merge(pay, on=["race_id", "a", "b"], how="left").fillna({"payout": 0.0})
        hats = pd.read_parquet(pool_paths.DATA / f"payout-{target}-K{MINUTES}-{ticket}.parquet", columns=["race_id", "a", "b", "odds_hat"])
        return table.merge(hats, on=["race_id", "a", "b"], how="left")

    bracket = odds_and_hats(frame_ticket)
    parts = [by_frame(odds_and_hats(PAIRS[frame_ticket]), frames, frame_ticket == "枠単", ("odds", "odds_hat"))]
    if frame_ticket == "枠単":
        same = by_frame(odds_and_hats("馬連"), frames, False, ("odds", "odds_hat"))
        parts.append(same[same["a"] == same["b"]])
    horses = pd.concat(parts, ignore_index=True)
    out = bracket.merge(horses, on=["race_id", "a", "b"], suffixes=("_frame", "_horse")).merge(races[["race_id", "date"]], on="race_id")
    out["period"] = [base.period_of(target, date) for date in out["date"]]
    out["kind"] = np.select([out["a"].eq(out["b"]), out["count"].eq(1)], ["ゾロ目", "1頭どうし"], "2頭以上の枠を含む")
    return out


def returns(part: pd.DataFrame, take_frame: np.ndarray) -> float:
    """1つの組に同じ金額ずつ買ったときの回収率。"""
    paid = np.where(take_frame, np.where(part["payout"] > 0, part["odds_frame"], 0.0), np.where(part["hit"] > 0, part["odds_horse"], 0.0))
    return paid.mean()


def lines(target: str, ticket: str, table: pd.DataFrame) -> list[dict]:
    out = []
    cut = pd.cut(table["odds_horse"], BANDS, right=False)
    names, band = [str(one) for one in cut.cat.categories], cut.astype(str)
    for period in ("前", "作る", "選ぶ"):
        for kind in ("全部", "1頭どうし", "2頭以上の枠を含む", "ゾロ目"):
            for name in ("全部", "30倍未満", *names):
                keep = (table["period"] == period) & ((kind == "全部") | (table["kind"] == kind)) & ((name == "全部") | (band == name) | ((name == "30倍未満") & (table["odds_horse"] < 30)))
                part = table[keep]
                if len(part) < 100:
                    continue
                gap = np.log(part["odds_frame"] / part["odds_horse"])
                live = part[np.isfinite(part["odds_hat_frame"]) & np.isfinite(part["odds_hat_horse"])]
                row = {"対象": target, "枠": ticket, "期間": period, "組の形": kind, "合成オッズの帯": name, "組の数": len(part), "当たり": int((part["hit"] > 0).sum()), "差の中央": gap.median(), "差の大きさの中央": gap.abs().median(),
                       "枠が高い割合": (gap > 0).mean(), "いつも馬番": returns(part, np.zeros(len(part), dtype=bool)), "いつも枠": returns(part, np.ones(len(part), dtype=bool)), "高いほう（確定を知っていた場合）": returns(part, (gap > 0).to_numpy())}
                if len(live) >= 100:
                    guess, truth = (live["odds_hat_frame"] > live["odds_hat_horse"]).to_numpy(), (live["odds_frame"] > live["odds_horse"]).to_numpy()
                    # 確定オッズでの得（当たり外れの運を除いた比べ）: 高いほうを知っていた場合の倍率に対して、どこまで取れたか
                    weight = 1.0 / live["odds_horse"].to_numpy()
                    chosen = np.where(guess, live["odds_frame"], live["odds_horse"]) / live["odds_horse"]
                    best = np.maximum(live["odds_frame"], live["odds_horse"]) / live["odds_horse"]
                    row |= {"14分前のある組": len(live), "見込みで高いほうを当てた割合": (guess == truth).mean(), "見込みで枠を選んだ割合": guess.mean(), "同じ組・いつも馬番": returns(live, np.zeros(len(live), dtype=bool)), "同じ組・いつも枠": returns(live, np.ones(len(live), dtype=bool)),
                            "同じ組・見込みで選ぶ": returns(live, guess), "同じ組・確定で選ぶ（参考）": returns(live, truth),
                            "倍率: 枠÷馬番（売れ方の重み）": np.average(live["odds_frame"] / live["odds_horse"], weights=weight), "倍率: 見込みで選ぶ÷馬番": np.average(chosen, weights=weight), "倍率: 確定で選ぶ÷馬番（参考）": np.average(best, weights=weight)}
                out.append(row)
    return out


def impact(target: str, ticket: str, table: pd.DataFrame) -> list[dict]:
    """自分の1点で枠のオッズがどれだけ下がるか（作る＋選ぶの、票数の中央のレースで）。"""
    sold = pd.read_parquet(base.DATA / "sold.parquet")
    votes = sold[(sold["ticket"] == ticket) & sold["race_id"].isin(set(table.loc[table["period"] != "前", "race_id"])) & (sold["votes"] > 0)]["votes"].median()
    out = []
    for odds in (5, 10, 30, 100):
        on = votes * RATE[ticket] / odds
        out.append({"対象": target, "枠": ticket, "票数の中央（100円単位）": votes, "オッズ": odds, **{f"{yen}円で": RATE[ticket] * (votes + yen / 100) / (on + yen / 100) / odds for yen in (100, 500, 1000, 3000)}})
    return out


def main() -> None:
    common.lower_priority()
    rows, moves = [], []
    for target in base.TARGETS:
        for ticket in PAIRS:
            if ticket == "枠単" and target not in (base.GRADED, base.SOUTH):
                continue
            table = paired(target, ticket)
            rows += lines(target, ticket, table)
            moves += impact(target, ticket, table)
            print(target, ticket, f"{len(table):,}", flush=True)
    pd.DataFrame(rows).to_csv(pool_paths.REPORT / "枠の研究.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(moves).to_csv(pool_paths.REPORT / "枠の研究-自分の票の影響.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
