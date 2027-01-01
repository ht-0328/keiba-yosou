"""入口 H52: 発走 10分前に期待値 1.0 以上の馬のうち、確定のオッズの見立て（H48）で 1.0 を割る馬を外すと、残りの単勝の回収率が上がるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h52_forecast_value_filter.py

- 確率は H36 の形（今の予想の1着の確率 ＋ 1着の段の点数 s1。重みは 2025年9月〜12月で決めたもの）。
- 確定のオッズの見立て = 10分前の単勝オッズ × 10分前の市場の確率 ÷ 見立ての市場の確率（見立ては H48 の「動き3つ」。重みは前の期間まで）。
- 主な指標は、残した馬の回収率 − 外した馬の回収率（確定の払戻で精算。2026年1月〜12月13日・断面のそろったレース）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H52-確定のオッズの見立てで外す.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_ratio_gap_interval, day_ratio_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h07_odds_moves import snapshot_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h36_regular_forecast import STAGE_FORM, form_probabilities, regular_horses  # noqa: E402
from 帯狙いの検証2027.cycles.h48_final_odds_forecast import MAIN, spec_forecast  # noqa: E402

#: 期待値の線（登録した値。変えない）と、数える期間（重みを決めた期間の後）。
VALUE_LINE = 1.0
_FIRST, _LAST = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-13")
#: 見立ての期待値の帯（並べるだけ）。
_BANDS = ((0.0, 0.9), (0.9, 1.0), (1.0, 1.1), (1.1, 1.3), (1.3, np.inf))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    report(forecast_ratio(), "# H52 確定のオッズの見立てで、期待値 1.0 以上の馬を外す", "H52-確定のオッズの見立てで外す.md")


def report(ratio: pd.DataFrame, title: str, file: str) -> None:
    """``ratio``（race_id・no・ratio = 10分前の市場の確率 ÷ 見立ての市場の確率）で外した結果を書く。"""
    picked = picked_horses(ratio)
    kept = picked["見立ての期待値"].to_numpy() >= VALUE_LINE
    text = [title, "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"10分前の期待値 {VALUE_LINE} 以上の馬: {len(picked):,}頭（{picked['race_id'].nunique():,}レース・{picked['date'].min():%Y-%m-%d}〜{picked['date'].max():%Y-%m-%d}）。", "",
            "## 主な指標: 残した馬の回収率 − 外した馬の回収率", "", pd.DataFrame([gap_row(picked, kept)]).to_markdown(index=False), "",
            "## 選び方ごとの単勝（確定の払戻）", "", pd.DataFrame([group_row("10分前の期待値だけで選んだ全部", picked), group_row("残した馬（見立てでも 1.0 以上）", picked[kept]),
                                                    group_row("外した馬（見立てでは 1.0 未満）", picked[~kept])]).to_markdown(index=False), "",
            "## 見立ての期待値の帯ごと", "", pd.DataFrame(band_rows(picked)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / file).write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def picked_horses(ratio: pd.DataFrame) -> pd.DataFrame:
    """10分前の期待値が線以上の馬。列: race_id・date・no・won・final_odds・win10・確率・10分前の期待値・見立ての期待値。"""
    frame = regular_horses()
    frame["確率"] = form_probabilities(frame)[0][STAGE_FORM]
    frame = frame.merge(ratio, on=["race_id", "no"], how="inner")
    frame = frame[(frame["date"] >= _FIRST) & (frame["date"] <= _LAST)]
    return with_values(frame)


def forecast_ratio() -> pd.DataFrame:
    """馬ごとの「10分前の市場の確率 ÷ 見立ての市場の確率」（見立ての無い行は入れない）。列: race_id・no・ratio。"""
    horses = snapshot_horses()
    forecast = spec_forecast(horses, MAIN)[0]
    known = np.isfinite(forecast)
    return pd.DataFrame({"race_id": horses["race_id"].to_numpy()[known], "no": horses["no"].to_numpy()[known], "ratio": horses["q10"].to_numpy()[known] / forecast[known]})


def with_values(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame``（確率・win10・ratio）に期待値の列を足して、10分前の期待値が線以上の行だけを返す。"""
    value = frame["確率"] * frame["win10"]
    out = frame.assign(**{"10分前の期待値": value, "見立ての期待値": value * frame["ratio"]})
    return out[out["10分前の期待値"] >= VALUE_LINE].reset_index(drop=True)


def gap_row(picked: pd.DataFrame, kept: np.ndarray) -> dict[str, object]:
    """残した馬の回収率 − 外した馬の回収率と、開催日ごとの引き直し（片側の p 値は、差が 0 以下になった割合）。"""
    payout = np.where(picked["won"], picked["final_odds"], 0.0)
    gap = day_ratio_gap_interval(payout * kept, kept.astype(float), payout * ~kept, (~kept).astype(float), picked["date"].to_numpy())
    return {"残した馬": int(kept.sum()), "外した馬": int((~kept).sum()), **{key: round(value, 4) for key, value in gap.items()}}


def group_row(name: str, part: pd.DataFrame) -> dict[str, object]:
    back = day_ratio_interval(np.where(part["won"], part["final_odds"], 0.0), np.ones(len(part)), part["date"].to_numpy())
    return {"選び方": name, "頭": len(part), "的中": int(part["won"].sum()), "回収率": round(back["比"], 3), "90%の幅（下）": round(back["90%の幅（下）"], 3), "90%の幅（上）": round(back["90%の幅（上）"], 3),
            "確定 ÷ 10分前 のオッズの平均": round(float((part["final_odds"] / part["win10"]).mean()), 3) if len(part) else np.nan,
            "確定の期待値の平均": round(float((part["確率"] * part["final_odds"]).mean()), 3) if len(part) else np.nan}


def band_rows(picked: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for low, high in _BANDS:
        part = picked[(picked["見立ての期待値"] >= low) & (picked["見立ての期待値"] < high)]
        rows.append(group_row(f"{low}〜{high}" if np.isfinite(high) else f"{low}以上", part))
    return rows


if __name__ == "__main__":
    main()
