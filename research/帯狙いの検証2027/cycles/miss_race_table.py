"""レースの単位の表を作る: 予想が自分の見込み以上に外れた度合いと、発走前に分かるレースの材料。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .forward_weights import race_starts

_FLOOR = 1e-12
#: オッズを使わないレースの材料の名前。
PLAIN_MATERIALS = ("出走頭数", "クラス", "芝", "距離", "馬場状態", "月", "ハンデ戦", "2歳戦", "走数の少ない馬の割合", "強さの散らばり", "強さの上位の差", "先行争いの厳しさ",
                   "前に行く馬の数", "今日の内の傾きの大きさ", "今日の前の傾きの大きさ", "今日の済んだレースの数", "系統の食い違い_1着用", "系統の食い違い_3着以内用",
                   "いちばん上の馬の割れ方_1着用", "いちばん上の馬の割れ方_3着以内用", "点数の散らばり", "点数のいちばん高い値")
#: 市場の形の材料（並べる版だけが使う）。
MARKET_MATERIALS = ("市場のエントロピー", "市場のいちばん高い確率", "予想のエントロピー", "予想のいちばん高い確率")


def miss_race_table(frame: pd.DataFrame, probability: np.ndarray, extra: np.ndarray, g_columns: list[str], t_columns: list[str]) -> pd.DataFrame:
    """``frame`` はレース・馬番の順の馬の表、``probability`` は重ねた確率、``extra`` は市場の項を除いた点数。確率の無いレースは入れない。

    列: race_id・date・外れの度合い（−log 勝ち馬の確率 − エントロピー）・市場の外れの度合い・上積み・いちばん上の馬が勝ったか・その確率、と材料。
    """
    starts = race_starts(frame["race_id"].to_numpy())
    ends = np.append(starts[1:], len(frame))
    columns = {name: frame[name].to_numpy(dtype=float) for name in ("q_final", "出走頭数", "class_order", "距離", "condition_order", "month", "ハンデ戦", "age", "強さ", "強さ_走数",
                                                                   "先行争いの厳しさ", "前に行く馬の数", "今日_内の傾き", "今日_前の傾き", "今日_本数")}
    won, turf = frame["won"].to_numpy(), (frame["芝ダ"].astype(str) == "芝").to_numpy()
    g_values, t_values = frame[g_columns].to_numpy(), frame[t_columns].to_numpy()
    rows = []
    for start, end in zip(starts, ends):
        p = probability[start:end]
        if not np.isfinite(p).all():
            continue
        q, rating = columns["q_final"][start:end], np.sort(columns["強さ"][start:end])[::-1]
        winner, top = int(np.flatnonzero(won[start:end])[0]), int(np.argmax(p))
        entropy, market_entropy = float(-(p * np.log(np.maximum(p, _FLOOR))).sum()), float(-(q * np.log(q)).sum())
        rows.append({
            "race_id": frame["race_id"].iat[start], "date": frame["date"].iat[start],
            "外れの度合い": -np.log(max(p[winner], _FLOOR)) - entropy, "市場の外れの度合い": -np.log(q[winner]) - market_entropy,
            "上積み": np.log(max(p[winner], _FLOOR)) - np.log(q[winner]), "いちばん上の馬が勝った": float(top == winner), "いちばん上の馬の確率": float(p[top]),
            "出走頭数": columns["出走頭数"][start], "クラス": columns["class_order"][start], "芝": float(turf[start]), "距離": columns["距離"][start],
            "馬場状態": columns["condition_order"][start], "月": columns["month"][start], "ハンデ戦": columns["ハンデ戦"][start],
            "2歳戦": float(np.nanmax(columns["age"][start:end]) == 2), "走数の少ない馬の割合": float(np.mean(columns["強さ_走数"][start:end] <= 3)),
            "強さの散らばり": float(np.std(rating)), "強さの上位の差": float(rating[0] - rating[1]) if len(rating) > 1 else np.nan,
            "先行争いの厳しさ": columns["先行争いの厳しさ"][start], "前に行く馬の数": columns["前に行く馬の数"][start],
            "今日の内の傾きの大きさ": abs(columns["今日_内の傾き"][start]), "今日の前の傾きの大きさ": abs(columns["今日_前の傾き"][start]), "今日の済んだレースの数": columns["今日_本数"][start],
            "系統の食い違い_1着用": float(g_values[start:end].std(axis=1).mean()), "系統の食い違い_3着以内用": float(t_values[start:end].std(axis=1).mean()),
            "いちばん上の馬の割れ方_1着用": float(len(set(g_values[start:end].argmax(axis=0)))), "いちばん上の馬の割れ方_3着以内用": float(len(set(t_values[start:end].argmax(axis=0)))),
            "点数の散らばり": float(np.std(extra[start:end])), "点数のいちばん高い値": float(np.max(extra[start:end])),
            "市場のエントロピー": market_entropy, "市場のいちばん高い確率": float(q.max()), "予想のエントロピー": entropy, "予想のいちばん高い確率": float(p[top]),
        })
    return pd.DataFrame(rows)
