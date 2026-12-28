"""保存した先生のモデル（teach.py）を、買う時刻のオッズに当てて「市場からのずれ」を出す（前の研究の a32 と同じ考え方）。

市場の材料は、締め切りの見立てのオッズ（買う時刻のオッズ × exp(drift_all)）で作る。勝つ確率は、あとで log(市場の確率) ＋ ずれ のレースの中の割合にする。

    python forecast.py 10 [8 12 …]          # 先生の形は、できているもの全部
出力は south/data/raw-K<分>.parquet（race_id・horse_no・lm = 締め切りの見立ての市場の対数確率・<形>-s<種> = ずれ）。
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import setup

import a32_transfer
import ahead
import common
import teach


def saved(year: int) -> dict[str, lgb.Booster]:
    """その年のレースに使う先生のモデル（形と種ごと）。"""
    out = {}
    for path in sorted(teach.MODELS.glob(f"*-{year}-s*.txt")):
        form, _, seed = path.stem.rsplit("-", 2)
        out[f"{form}-{seed}"] = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
    return out


def rows(offset: int, moves: pd.DataFrame, last: str = "") -> pd.DataFrame:
    """買う時刻の表に材料を全部付け、市場の材料を締め切りの見立てで作ったもの。"""
    features = (teach.MODELS / "features.txt").read_text(encoding="utf-8").split("\n")
    deck = pd.read_parquet(setup.DATA / f"deck-K{offset}{ahead.ending(last)}.parquet")
    deck = deck.merge(moves[["race_id", "horse_no", "drift_all"]], on=["race_id", "horse_no"], how="inner").rename(columns={"drift_all": "drift_full"}).assign(won_full=np.nan)
    table = a32_transfer.with_materials(deck, [name for name in features if name.startswith("f_")])
    return a32_transfer.with_market(table, "close")


def predict(offset: int, last: str = "") -> pd.DataFrame:
    features = (teach.MODELS / "features.txt").read_text(encoding="utf-8").split("\n")
    moves = pd.read_parquet(setup.DATA / f"moves-K{offset}{ahead.ending(last)}.parquet")
    table = rows(offset, moves, last)
    out = table[["race_id", "horse_no"]].assign(lm=table["m_log_prob"])
    for year in sorted(table["race_date"].str[:4].unique()):
        mask = (table["race_date"].str[:4] == year).to_numpy()
        for name, model in saved(int(year)).items():
            out.loc[mask, name] = model.predict(table.loc[mask, features], raw_score=True, num_threads=4)
    return out


def main() -> None:
    common.lower_priority()
    for offset in [int(v) for v in sys.argv[1:]]:
        table = predict(offset)
        table.to_parquet(setup.DATA / f"raw-K{offset}.parquet", index=False)
        print(f"K={offset}: {len(table):,} 頭・{[name for name in table.columns if '-s' in name]}", flush=True)


if __name__ == "__main__":
    main()
