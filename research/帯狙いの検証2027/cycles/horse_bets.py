"""選んだ馬の単勝・複勝を 100円ずつ買ったときの成績と、同じオッズの帯の馬との比べ方。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .day_bootstrap import day_ratio_gap_interval, day_ratio_interval

#: 確定の単勝オッズの帯の境目と名前。
_EDGES = (0.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, np.inf)
BAND_NAMES = ("2倍未満", "2〜3", "3〜5", "5〜7", "7〜10", "10〜15", "15〜20", "20〜30", "30〜50", "50〜100", "100倍以上")


def odds_band(odds: np.ndarray) -> np.ndarray:
    """確定の単勝オッズの帯の番号（``BAND_NAMES`` の位置）。"""
    return np.searchsorted(np.asarray(_EDGES[1:-1]), odds, side="right")


def band_return(frame: pd.DataFrame) -> np.ndarray:
    """``frame`` の全部の馬で数えた、オッズの帯ごとの単勝の回収率を、馬の行に並べたもの（その帯のふつうの馬を買ったときの見込み）。"""
    band = odds_band(frame["final_odds"].to_numpy())
    pay = np.where(frame["won"], frame["final_odds"], 0.0)
    by_band = pd.Series(pay).groupby(band).mean()
    return by_band.reindex(band).to_numpy()


def win_row(chosen: pd.DataFrame) -> dict[str, object]:
    """単勝を確定オッズで 100円ずつ買ったとき。``chosen`` の列: date・won・final_odds・q_final・p。``baseline``（帯の見込み）があれば差も出す。"""
    pay, ones = np.where(chosen["won"], chosen["final_odds"], 0.0), np.ones(len(chosen))
    days = chosen["date"].to_numpy()
    hit = day_ratio_interval(chosen["won"].to_numpy(dtype=float), chosen["q_final"].to_numpy(), days)
    back = day_ratio_interval(pay, ones, days)
    row = {"頭": len(chosen), "的中": int(chosen["won"].sum()), "市場の見込み": round(float(chosen["q_final"].sum()), 1),
           "点数の見込み": round(float(chosen["p"].sum()), 1), "的中 ÷ 市場": _spread(hit), "回収率": _spread(back)}
    if "baseline" in chosen.columns:
        gap = day_ratio_gap_interval(pay, ones, chosen["baseline"].to_numpy(), ones, days)
        row.update({"同じ帯の馬の回収率": round(float(chosen["baseline"].mean()), 3), "差": _spread(gap, "差"), "差の片側のp": round(gap["片側のp"], 4)})
    return row


def place_row(chosen: pd.DataFrame) -> dict[str, object]:
    """複勝を 100円ずつ買ったとき。``chosen`` の列: date・placed・place_pay・top3_final。"""
    days, ones = chosen["date"].to_numpy(), np.ones(len(chosen))
    hit = day_ratio_interval(chosen["placed"].to_numpy(dtype=float), chosen["top3_final"].to_numpy(), days)
    back = day_ratio_interval(chosen["place_pay"].to_numpy() / 100.0, ones, days)
    return {"頭": len(chosen), "3着以内": int(chosen["placed"].sum()), "市場の見込み（Harville）": round(float(chosen["top3_final"].sum()), 1),
            "3着以内 ÷ 市場": _spread(hit), "複勝の回収率": _spread(back)}


def _spread(interval: dict[str, float], key: str = "比") -> str:
    """「値（幅の下〜上）」の文字。"""
    return f"{interval[key]:.3f}（{interval['90%の幅（下）']:.3f}〜{interval['90%の幅（上）']:.3f}）"
