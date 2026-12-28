"""ばんえいの買った組の、当たる見込みと実際・見込みの回収率と実際を、券種・期間・時期ごとに並べる。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/m06_expected_vs_real.py"

- 見込みの回収率（見積もりのオッズ）= 当たる見込み × 見積もりの払戻（買う線に使った値）。
- 見込みの回収率（確定オッズ）= 当たる見込み × その組の確定オッズ。予想が正しければ、実際はここに寄る。
- 市場の見込み = 払戻率 ÷ 確定オッズ。買った組が市場のとおりにしか当たらないときの的中率。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import banei_replay as replay  # noqa: E402
import market  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ["race_id", "ticket", "a", "b", "c"]
OUT = replay.base.REPORTS / "audit" / "data"


def bought() -> pd.DataFrame:
    """買った組（返還は除く）に、見込みと確定オッズと実際を付けた表。"""
    cand = pd.read_parquet(replay.runs.DATA / "cand-main-mix.parquet").astype({"a": int, "b": int, "c": int})
    parts = {name: pd.read_parquet(replay.runs.DATA / f"cand-main-{name}.parquet", columns=[*KEYS, "p", "ev"]).astype({"a": int, "b": int, "c": int}).rename(columns={"p": f"p_{name}", "ev": f"ev_{name}"}) for name in ("seen", "blind")}
    out = replay.saved().merge(cand, on=KEYS, how="left")
    for part in parts.values():
        out = out.merge(part, on=KEYS, how="left")
    finals = pd.concat([pd.read_parquet(replay.base.DATA / f"final-{ticket}.parquet", filters=[("race_id", "in", list(out["race_id"].unique()))]).assign(ticket=ticket) for ticket in out["ticket"].unique()])
    finals[["a", "b", "c"]] = finals[["a", "b", "c"]].fillna(0).astype(int)
    out = out.merge(finals.rename(columns={"odds": "final"}), on=KEYS, how="left")
    out["rate"] = out["ticket"].map(market.RATE)
    return out[out["back"].notna()].assign(hit=lambda t: t["back"] > 0, period=lambda t: np.where(t["date"] < "2025-07-01", "作る", "選ぶ"), quarter=lambda t: pd.PeriodIndex(t["date"], freq="Q").astype(str))


def line(part: pd.DataFrame) -> dict[str, object]:
    wanted, real = part["p"].sum(), part["hit"].sum()
    return {"点数": len(part), "当たり": int(real), "予想の見込み": round(wanted, 1), "差σ": round((real - wanted) / np.sqrt((part["p"] * (1 - part["p"])).sum()), 1), "使う形の見込み": round(part["p_seen"].sum(), 1), "使わない形の見込み": round(part["p_blind"].sum(), 1), "市場の見込み": round((part["rate"] / part["final"]).sum(), 1),
            "回収率": round(part["back"].mean(), 3), "見込み（見積もり）": round(part["ev"].mean(), 3), "見込み（確定）": round((part["p"] * part["final"]).mean(), 3), "確定÷見積もりの中央": round((part["final"] / part["odds_hat"]).median(), 3)}


def main() -> None:
    table = bought()
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    for by in (["period", "ticket"], ["period"], ["quarter"]):
        found = pd.DataFrame({" ".join(map(str, key if isinstance(key, tuple) else (key,))): line(part) for key, part in table.groupby(by)}).T
        print(found.to_string(), "\n", flush=True)
        found.to_csv(OUT / f"ばんえい-見込みと実際-{'-'.join(by)}.csv", encoding="utf-8")
    band = pd.cut(table["ev"] / table["ticket"].map({"単勝": 1.25, "馬連": 1.30, "3連複": 1.55}), [0.99, 1.05, 1.15, 1.3, 9])
    print(pd.DataFrame({f"線の{key}倍 {period}": line(part) for (key, period), part in table.groupby([band, "period"], observed=True)}).T.to_string())


if __name__ == "__main__":
    main()
