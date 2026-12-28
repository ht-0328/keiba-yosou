"""全レースの全部の買い目の表を作る。 n07_candidates.py <名前> <2段目の表の名前> <分前> [期間]

出力: data/cand-<名前>.parquet（race_id・date・ticket・a・b・c・p・odds_hat・ev・back〔100円あたりの払戻÷100。返還は 1〕）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import runs
import ability
import base
import candidates
import common
import money
import odds


def build(table: pd.DataFrame, minutes: int, period: str = "作る＋選ぶ") -> pd.DataFrame:
    book = money.Book.read()
    on_sale = book.sold[(book.sold["sold"] == 1)].set_index(["race_id", "ticket"]).index
    on_sale = pd.DataFrame(index=on_sale[on_sale.get_level_values(0).isin(set(table["race_id"]))])
    frames = pd.concat([odds.live(base.BANEI, name, minutes)[1] for name in (["作る＋選ぶ", "最後"] if period == "最後" else ["作る＋選ぶ"])])
    bracket = {race: dict(zip(zip(part["a"], part["b"]), part["odds"])) for race, part in frames.groupby("race_id", sort=False)}
    done = set(book.payouts["race_id"])
    models, parts, chunk, share = candidates.pool_models(), [], [], {}
    groups = [(race, part) for race, part in table.groupby("race_id", sort=False) if race in done and len(part) >= 5]
    for at, (race, horses) in enumerate(groups, 1):
        chunk.append(candidates.table_of(horses, candidates.tickets_sold(on_sale, race), bracket.get(race, {})).assign(race_id=race))
        share[race] = candidates.share_of(horses)
        if at % 500 == 0 or at == len(groups):
            parts.append(candidates.fill_pools(pd.concat(chunk, ignore_index=True), share, models).drop(columns=["h", "heads"]))
            chunk, share = [], {}
            print(at, flush=True)
    out = pd.concat(parts, ignore_index=True)
    settled = money.settle(out.assign(stake=100), book)
    out = out.merge(settled[["race_id", "ticket", "a", "b", "c", "payout", "refunded"]], on=["race_id", "ticket", "a", "b", "c"])
    out["back"] = np.where(out["refunded"], np.nan, out["payout"] / 100)
    out["date"] = out["race_id"].map(table.drop_duplicates("race_id").set_index("race_id")["date"]).astype(str).str[:10]
    return out.drop(columns=["payout", "refunded"]).astype({"p": "float32", "ev": "float32", "odds_hat": "float32", "a": "int8", "b": "int8", "c": "int8"})


def main() -> None:
    common.lower_priority()
    name, source, minutes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    table = pd.read_parquet(runs.DATA / f"stage2-{source}.parquet")
    if source.startswith("blind"):          # オッズを使わない形は、世間の割合も材料からの見立てにする
        table["m"] = ability.softmax(table["crowd"].to_numpy(), ability.starts_of(table["race_id"].to_numpy()))
    build(table, minutes).to_parquet(runs.DATA / f"cand-{name}.parquet", index=False)


if __name__ == "__main__":
    main()
