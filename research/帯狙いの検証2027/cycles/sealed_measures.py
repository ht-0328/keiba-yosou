"""封をした期間の最終の確かめ（H40・H41・H42）の数え方。値は全部引数で受け取り、重みや線をここで決め直さない。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from 帯狙い.virtual_rules import WIN_VALUE_LINE
from 帯狙い.virtual_win_picks import ALL_HORSES, PLAIN, PLUS

from ..analysis.combo_year import ComboYear
from .combo_scores import attach_scores
from .conditional_logit import ConditionalLogit
from .day_bootstrap import day_mean_interval, day_ratio_interval
from .h23_narrowing_races import race_rows
from .h34_other_tickets import sum_features
from .h37_stage_scores_trifecta import FORMS, STAGE_COLUMNS, features_of

#: 封をした期間で数える案の数（H40・H41・H42・H59。台帳で決めた数で、あとから変えない）と、1つの案の線（片側）。
CASES = 4
LINE = 0.05 / CASES
TRIFECTA, TRIO = "3連単", "3連複"
_STAKE = 100.0
_TRIFECTA_FORM = "段ごとの点数（登録した形）"


def combo_races(kind: str, combos: ComboYear, scores: pd.DataFrame, weights: list[float]) -> pd.DataFrame:
    """H40（3連単）・H41（3連複）の、レースごとの表（``race_rows`` の列）。全部の馬に点数のあるレースだけ（1つも無ければ ``ValueError``）。

    3連単の組の確率 ∝ 市場^w × exp(a × 1着の馬の s1 + b × 2着の馬の s2 + c × 3着の馬の s3)。
    3連複の組の確率 ∝ 市場^w × exp(a × 3頭の s1 の合計 + b × s2 の合計 + c × s3 の合計)。``weights`` は固定した (w, a, b, c)。
    """
    year = attach_scores(combos, scores, STAGE_COLUMNS)
    if year[0].race_count == 0:
        raise ValueError(f"{kind}: 全部の馬に点数のあるレースが無い")
    features = features_of(year, FORMS[_TRIFECTA_FORM]) if kind == TRIFECTA else sum_features(year, STAGE_COLUMNS)
    return race_rows(year[0], ConditionalLogit.probability(features, np.array(weights), year[0].starts[:-1]))


def win_rows(picks: list[dict[str, Any]], payouts: pd.DataFrame) -> pd.DataFrame:
    """H42 の、勝ち馬ごとの表（race_id・date・馬番・予想・予想＋点数。同着なら2行）。

    ``picks`` は、レースごとの ``rid``・``開催日``・``見立て``（``VirtualWinPicks.picks`` の返す形）。``payouts`` は単勝の払戻（race_id・combo・yen）。
    """
    winners = payouts.groupby("race_id")["combo"].apply(lambda combos: [int(combo) for combo in combos]).to_dict()
    rows = []
    for item in picks:
        chances = {name: {horse["馬番"]: horse["確率"] for horse in item["見立て"][name][ALL_HORSES]} for name in (PLAIN, PLUS)}
        for number in winners.get(item["rid"], []):
            if number in chances[PLAIN]:
                rows.append({"race_id": item["rid"], "date": pd.Timestamp(item["開催日"]), "馬番": number, PLAIN: chances[PLAIN][number], PLUS: chances[PLUS][number]})
    return pd.DataFrame(rows, columns=["race_id", "date", "馬番", PLAIN, PLUS])


def main_rows(trifecta: pd.DataFrame, trio: pd.DataFrame, wins: pd.DataFrame) -> list[dict[str, object]]:
    """主な指標の3行（判定はこの3行だけでする）。"""
    gain = day_mean_interval(trifecta["上積み"].to_numpy(), trifecta["date"].to_numpy())
    cheap = day_ratio_interval(trio["割安の払戻"].to_numpy(), trio["割安の組"].to_numpy() * _STAKE, trio["date"].to_numpy())
    # 回収率が 100% 以下 ⟺ 払戻の合計 − 投資の合計 が 0 以下。同じ引き直しで、その割合を数える
    under = day_mean_interval((trio["割安の払戻"] - trio["割安の組"] * _STAKE).to_numpy(), trio["date"].to_numpy())
    lift = day_mean_interval(np.log(wins[PLUS].to_numpy() / wins[PLAIN].to_numpy()), wins["date"].to_numpy())
    return [
        _verdict("H40", "当たった3連単の組の対数の確率の、確定の市場との差（0 より大きいか）", len(trifecta), gain["平均"], gain, gain["片側のp"]),
        _verdict("H41", "3連複の割安の組の回収率（1.0 より大きいか）", len(trio), cheap["比"], cheap, under["片側のp"]),
        _verdict("H42", "勝ち馬の対数の確率の、予想そのままとの差（0 より大きいか）", len(wins), lift["平均"], lift, lift["片側のp"]),
    ]


def win_bet_rows(picks: list[dict[str, Any]], payouts: pd.DataFrame) -> list[dict[str, object]]:
    """並べる表: ◎ と、期待値（確率 × 発走前の単勝オッズ）が線以上の馬を、100円ずつ買ったときの的中率と回収率（予想そのままと並べる）。"""
    yen = payouts.assign(no=payouts["combo"].astype(int)).groupby(["race_id", "no"])["yen"].sum().to_dict()
    rows = []
    for name in (PLAIN, PLUS):
        tops = [(item["開催日"], yen.get((item["rid"], item["見立て"][name]["◎"]), 0.0)) for item in picks]
        valued = [(item["開催日"], yen.get((item["rid"], horse["馬番"]), 0.0)) for item in picks for horse in item["見立て"][name]["期待値の馬"]]
        rows += [_bet_row(name, "◎（いちばん確率の高い馬）", tops), _bet_row(name, f"期待値 {WIN_VALUE_LINE} 以上の馬", valued)]
    return rows


def _verdict(case: str, what: str, races: int, value: float, interval: dict[str, float], p_value: float) -> dict[str, object]:
    return {"案": case, "主な指標": what, "レース": races, "値": round(value, 5), "90%の幅": f"{interval['90%の幅（下）']:.5f}〜{interval['90%の幅（上）']:.5f}",
            "片側のp": round(p_value, 5), "線": LINE, "線を超えたか": "超えた" if p_value < LINE else "超えない"}


def _bet_row(name: str, kind: str, bets: list[tuple[str, float]]) -> dict[str, object]:
    if not bets:
        return {"見立て": name, "買い方": kind, "頭": 0}
    backs = np.array([back for _, back in bets])
    interval = day_ratio_interval(backs, np.full(len(bets), _STAKE), np.array([day for day, _ in bets]))
    return {"見立て": name, "買い方": kind, "頭": len(bets), "的中率": round(float((backs > 0).mean()), 4), "回収率": round(interval["比"], 3),
            "90%の幅": f"{interval['90%の幅（下）']:.3f}〜{interval['90%の幅（上）']:.3f}"}
