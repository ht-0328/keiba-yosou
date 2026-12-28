"""材料の表に、その日の結果やその後の情報が入っていないかを、「当時の表」を作り直して確かめる。

    uv run python "research/地方の4対象の予想/analysis/audit/a05_future_leak.py" 2025-03-26 2025-10-09

やり方: 事実表を指定日までで切り、指定日の行は、着順・時計・通過順・上がり・確定オッズ・人気・払戻を消す（出馬表しか無かった朝の姿）。
そこから前の研究の a01_features.build で材料を作り直し、本物の表の同じ行と、列ごとに比べる。違いが出る列は、当日かその後の情報を使っている。
当日の傾向の材料（f_today_*）は当日の前のレースの結果を使うので、違って当たり前。別に、前のレースだけで作られているかを見る。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402
import common  # noqa: E402
import a01_features as old  # noqa: E402

RESULT_COLUMNS = ("popularity", "win_odds", "finish", "finish_time", "time_diff", "corner4", "last3f", "first_corner_rank", "win_payout", "place_payout", "last3f_rank")
KEYS = ["race_id", "horse_no"]
TOLERANCE = 0.02


def as_of(facts: pd.DataFrame, day: str) -> pd.DataFrame:
    """``day`` の朝の事実表。取消・除外は、朝にはまだ分からないので「走る」に戻す（出走取消 1 は顔ぶれから外れるので、そのまま）。"""
    date = facts["race_date"].astype(str).str[:10]
    out = facts[date <= day].copy()
    today = out["race_date"].astype(str).str[:10] == day
    for name in RESULT_COLUMNS:
        out[name] = out[name].astype("float64")
        out.loc[today, name] = np.nan
    out.loc[today & out["abnormal"].isin(["2", "3", "4", "5"]), "abnormal"] = "0"
    out.loc[today, "ran"] = True
    return out


def differences(then: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """列ごとの、違う行の割合と、違いの大きさ。"""
    joined = then.merge(now, on=KEYS, suffixes=("", "_now"))
    rows = []
    for name in [name for name in then.columns if name.startswith("f_")]:
        a, b = joined[name].to_numpy(dtype=float), joined[f"{name}_now"].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        gap = np.abs(a - b)
        differ = (np.isfinite(a) != np.isfinite(b)) | (both & (gap > TOLERANCE * np.maximum(1.0, np.abs(b))))
        rows.append((name, differ.mean(), np.nanmax(np.where(both, gap, np.nan)) if both.any() else np.nan))
    return pd.DataFrame(rows, columns=["材料", "違う行の割合", "違いの最大"])


def main() -> None:
    common.lower_priority()
    facts = pd.read_parquet(common.FACTS)
    now = pd.read_parquet(common.FEATURES)
    for day in sys.argv[1:]:
        if day >= base.FINAL_FROM:
            raise SystemExit("最後の評価の期間は使いません")
        path = base.REPORTS / "audit" / f"当時の事実表-{day}.parquet"
        as_of(facts, day).to_parquet(path, index=False)
        then = old.build(path)
        path.unlink()
        then = then[then["race_date"].astype(str).str[:10] == day]
        real = now[now["race_date"].astype(str).str[:10] == day]
        found = differences(then, real)
        bad = found[found["違う行の割合"] > 0].sort_values("違う行の割合", ascending=False)
        print(f"{day}: 当時の行 {len(then)}・本物の行 {len(real)}・材料 {len(found)} 個・違いのある材料 {len(bad)} 個")
        print(bad.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
