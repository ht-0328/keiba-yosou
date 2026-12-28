"""南関東のこわす試験1: 先生（市場からのずれを学ぶモデル）を、その年以後の着順・確定オッズを全部でたらめにしてから学び直し、保存されたモデルと同じ予想になるか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s02_break_year.py" south 2025 1      # 形・年・種
    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s02_break_year.py" south 2025 1 効き  # 1年早い日からこわす（変わるはず。こわし方が効いているかの確かめ）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402,F401
import broken  # noqa: E402
import common  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import teach  # noqa: E402

RESULTS = ["finish", "win_odds", "win_payout"]


def spoiled(read, first: str):
    """事実の表を読む関数を、``first`` 以後の結果をこわして返すものにする（能力の予想の表には答えの列が無いので、そのまま通る）。"""
    def reader(path, *args, **kwargs):
        table = read(path, *args, **kwargs)
        if not {"race_id", "race_date", *RESULTS} <= set(table):
            return table
        ran = table["ran"].astype(bool) & (table["win_odds"] > 0)
        return broken.shuffled(table, RESULTS, ((table["race_date"].astype(str) >= first) & ran).to_numpy())
    return reader


def main() -> None:
    common.lower_priority()
    form, year, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    first = f"{year - (1 if '効き' in sys.argv else 0)}-01-01"
    kept = teach.pd.read_parquet
    teach.pd.read_parquet = spoiled(kept, first)          # a30 の load も同じ pandas を使う
    try:
        table, features = teach.teacher.load()
    finally:
        teach.pd.read_parquet = kept
    base_rows = int((table["year"] <= teach.variants.BASE_YEAR).sum())
    train, weight = teach.rows_for(table, form, year)
    model = teach.fit(train, features, teach.tree_count(len(train), base_rows), seed, weight)
    saved = lgb.Booster(model_str=(teach.MODELS / f"{form}-{year}-s{seed}.txt").read_text(encoding="utf-8"))
    part = table[(table["year"] == year) & table["venue"].isin(teach.setup.VENUES)][features]          # 材料だけ（こわした年の答えは使わない）
    gap = np.abs(model.predict(part, raw_score=True) - saved.predict(part, raw_score=True))
    print(f"{form}-{year}-s{seed}（{first} 以後をこわした）: 学ぶ {len(train):,} 行・当てる {len(part):,} 頭・ずれの差の最大 {gap.max():.1e}・平均 {gap.mean():.1e}", flush=True)


if __name__ == "__main__":
    main()
