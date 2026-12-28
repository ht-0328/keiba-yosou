"""試した買い方を同じ物差しで数え、良くないものも含めて 試した方式.csv に残す部品。

買い目の表: race_id・date・ticket・back（100円あたりの払戻÷100。返還は欠損）・stake（円。省けば 100）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import runs
import base
import odds

LOG = runs.FOLDER / "試した方式.csv"
_races: dict[str, pd.DataFrame] = {}


def races(period: str) -> pd.DataFrame:
    if period not in _races:
        _races[period] = odds.races(base.BANEI, period)
        _races[period] = _races[period][_races[period]["stage"] == "7"]
    return _races[period]


def score(bets: pd.DataFrame, period: str, draws: int = 1000) -> dict[str, float]:
    all_races = races(period)
    low, high = base.PERIODS[base.BANEI][period]
    part = bets[(bets["date"] >= low) & (bets["date"] < high) & bets["back"].notna()]
    if part.empty:
        return {"期間": period, "購入率": 0.0, "点数": 0}
    stake = part["stake"].to_numpy(dtype=float) if "stake" in part else np.full(len(part), 100.0)
    paid = stake * part["back"].to_numpy()
    per_race = pd.DataFrame({"race_id": part["race_id"].to_numpy(), "s": stake, "b": paid}).groupby("race_id").sum()
    days = pd.Index(sorted(all_races["date"].unique()))
    per_day = pd.DataFrame({"d": part["date"].to_numpy(), "s": stake, "b": paid}).groupby("d").sum().reindex(days).fillna(0)
    pick = np.random.default_rng(1).integers(0, len(days), (draws, len(days)))
    back = per_day["b"].to_numpy()[pick].sum(axis=1) / np.maximum(per_day["s"].to_numpy()[pick].sum(axis=1), 1)
    order = np.sort(paid)
    gain = np.cumsum(per_day["b"].to_numpy() - per_day["s"].to_numpy())
    month = per_day.groupby(per_day.index.str[:7]).sum()
    return {"期間": period, "購入率": len(per_race) / len(all_races), "レース": len(per_race), "点数": len(part), "平均点数": len(part) / len(per_race), "的中率": float((per_race["b"] > 0).mean()), "回収率": paid.sum() / stake.sum(),
            "幅の下": float(np.quantile(back, 0.025)), "幅の上": float(np.quantile(back, 0.975)), "上位5件を除く": order[:-5].sum() / stake.sum(), "純利益": paid.sum() - stake.sum(),
            "最大の落ち込み": float((np.maximum.accumulate(np.append(0, gain)) - np.append(0, gain)).max()), "黒字の月": float((month["b"] > month["s"])[month["s"] > 0].mean())}


def record(form: str, bets: pd.DataFrame, note: str = "", show: bool = True) -> list[dict]:
    rows = [{"形": form, **score(bets, period), "ひとこと": note} for period in ("作る", "選ぶ")]
    table = pd.DataFrame(rows)
    old = pd.read_csv(LOG) if LOG.exists() else None
    (table if old is None else pd.concat([old, table], ignore_index=True).drop_duplicates(["形", "期間"], keep="last")).to_csv(LOG, index=False, encoding="utf-8")
    if show:
        print(line(form, rows), flush=True)
    return rows


def line(form: str, rows: list[dict]) -> str:
    cells = [f"{row['期間']} 率{row['購入率'] * 100:3.0f}% {row.get('平均点数', 0):4.1f}点 的中{row.get('的中率', 0) * 100:3.0f}% 回収{row.get('回収率', 0) * 100:4.0f}% ({row.get('幅の下', 0) * 100:3.0f}-{row.get('幅の上', 0) * 100:3.0f} 除5 {row.get('上位5件を除く', 0) * 100:3.0f} 月{row.get('黒字の月', 0) * 100:3.0f}%)" for row in rows]
    return f"{form:<44} " + " | ".join(cells)
