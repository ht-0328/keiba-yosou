"""長い表（2017年〜2026年9月）と短い表（〜2026年12月13日）を、両方にある材料だけでつないだ学習用の表を作る。元DB は読まない。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.paths import REPORTS
from .h09_market_residual import ODDS_COLUMNS
from .harville_top3 import harville_top3
from .research_period import check_research_dates

_LONG = REPORTS / "既存モデルの改善" / "tables" / "ascore_race_day"
_SHORT = REPORTS / "発走前のオッズで学び直す" / "tables" / "発走前.pkl"
#: 短い表と同じ行で、オッズの列が確定の値のままの表。短い表は「確定の単勝オッズ」の列にも発走前のオッズが入っているので、精算と市場の確率はこちらから取る。
_SHORT_FINAL = REPORTS / "発走前のオッズで学び直す" / "tables" / "確定.pkl"
_MARKET = ["won", "placed", "final_odds", "q_final", "top3_final", "rank", "popularity", "place_pay"]
#: 長い表に無い期間（短い表から足す行）の最初の日と、列を外す食い違いの割合。
EXTRA_FIRST, _MISMATCH = np.datetime64("2026-10-01"), 0.01
_KEY = ["鍵_レース", "鍵_馬番"]


def common_table() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """（馬の単位の表, 材料の表, 値が食い違うので外した列）。行は長い表の全部 ＋ 短い表の ``EXTRA_FIRST`` から先。

    両方の表にある同じ馬の行で、値が食い違う列（行の 1% 以上）は材料から外す（同じ名前でも作り方が違う列を入れないため）。
    短い表から足す行の、確定の単勝オッズ・着順・払戻は、オッズを確定の値のままにした表（``_SHORT_FINAL``）から取る。
    """
    long_ids, long_features, long_targets, long_eval = (pd.read_pickle(_LONG / f"{name}.pkl") for name in ("ids", "features", "targets", "evaluation"))
    short = pd.read_pickle(_SHORT)
    columns, dropped = _common_columns(long_ids, long_features, short)
    extra = (short.ids["開催日"].to_numpy().astype("datetime64[D]") >= EXTRA_FIRST)
    settled = pd.read_pickle(_SHORT_FINAL)
    if not (settled.ids["レースID"].to_numpy() == short.ids["レースID"].to_numpy()).all() or not (settled.ids["馬番"].to_numpy() == short.ids["馬番"].to_numpy()).all():
        raise ValueError("短い表と、確定のオッズの表の行がそろっていない")
    horses = pd.concat([_horses(long_ids, long_targets, long_eval), _horses(short.ids[extra], settled.targets[extra], settled.evaluation[extra])], ignore_index=True)
    check_research_dates(horses["date"], "研究の学習用の表")
    features = _categories(pd.concat([long_features[columns], short.features.loc[extra, columns]], ignore_index=True))
    return horses, features, dropped


def pre_race_horses(columns: list[str]) -> pd.DataFrame:
    """短い表（2021年8月から）の全部の行の馬の表に、``columns`` の発走前の値と、同じ列の確定の値（名前の後ろに「（確定）」）を付ける。

    ``win10`` は発走前の単勝オッズ。``columns`` はそのレースのオッズから作った列（``ODDS_COLUMNS``）を想定している。
    """
    short, settled = pd.read_pickle(_SHORT), pd.read_pickle(_SHORT_FINAL)
    if not (settled.ids["レースID"].to_numpy() == short.ids["レースID"].to_numpy()).all() or not (settled.ids["馬番"].to_numpy() == short.ids["馬番"].to_numpy()).all():
        raise ValueError("短い表と、確定のオッズの表の行がそろっていない")
    horses = _horses(short.ids, settled.targets, settled.evaluation)
    check_research_dates(horses["date"], "発走前のオッズの表")
    horses["win10"] = short.features["単勝オッズ"].to_numpy(dtype=float)
    for name in columns:
        horses[name] = short.features[name].to_numpy(dtype=float)
        horses[f"{name}（確定）"] = settled.features[name].to_numpy(dtype=float)
    return horses


def refresh_market(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame``（race_id・no のある馬の表）の、勝ち負け・確定の単勝オッズ・市場の確率・着順・払戻の列を、今の ``common_table`` の値に置き直す。

    前にとっておいた表は、2026年10月から先の行の「確定の単勝オッズ」に発走前のオッズが入っていた。読むたびに置き直して使う。
    """
    horses = common_table()[0]
    kept = frame.drop(columns=[name for name in _MARKET if name in frame.columns])
    return kept.merge(horses[["race_id", "no", *_MARKET]], on=["race_id", "no"], how="left")


def _common_columns(long_ids: pd.DataFrame, long_features: pd.DataFrame, short) -> tuple[list[str], list[str]]:
    """両方の表にある、そのレースのオッズを含まない列。同じ馬の行で値が食い違う列は外す。（使う列, 外した列）。"""
    names = [name for name in long_features.columns if name in short.features.columns and name not in ODDS_COLUMNS]
    both = _keyed(long_ids, long_features[names]).merge(_keyed(short.ids, short.features[names]), on=_KEY, suffixes=("_長", "_短"))
    dropped = []
    for name in names:
        one, other = both[f"{name}_長"], both[f"{name}_短"]
        if str(one.dtype) in ("str", "object", "string"):
            same = (one.astype(object) == other.astype(object)) | (one.isna() & other.isna())
        else:
            same = np.isclose(one.to_numpy(dtype=float), other.to_numpy(dtype=float), rtol=1e-6, atol=1e-9, equal_nan=True)
        if 1.0 - float(np.mean(same)) >= _MISMATCH:
            dropped.append(name)
    return [name for name in names if name not in dropped], dropped


def _keyed(ids: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """材料の表の前に、突き合わせの鍵（レースと馬番。材料の列の名前と重ならない名前にする）を付ける。"""
    keys = pd.DataFrame({_KEY[0]: ids["レースID"].to_numpy(), _KEY[1]: ids["馬番"].to_numpy()})
    return pd.concat([keys, features.reset_index(drop=True)], axis=1)


def _horses(ids: pd.DataFrame, targets: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    """馬の単位の表: race_id・date・no・won・placed・final_odds・q_final（レースで合計 1）・top3_final（Harville の3着以内の確率）。

    精算と診断に使う列も付ける: rank（確定着順。無ければ NaN）・popularity（確定の単勝人気）・place_pay（複勝の払戻。100円あたり・外れは 0）。
    """
    frame = pd.DataFrame({
        "race_id": ids["レースID"].to_numpy(), "date": ids["開催日"].to_numpy().astype("datetime64[D]"), "no": ids["馬番"].to_numpy(),
        "won": targets["1着"].to_numpy() == 1, "placed": targets["3着以内"].to_numpy() == 1, "final_odds": evaluation["確定の単勝オッズ"].to_numpy(dtype=float),
        "rank": evaluation["確定着順"].to_numpy(dtype=float, na_value=np.nan), "popularity": evaluation["確定の単勝人気"].to_numpy(dtype=float, na_value=np.nan),
        "place_pay": evaluation["複勝の払戻"].to_numpy(dtype=float),
    })
    inverse = 1.0 / frame["final_odds"].where(frame["final_odds"] > 0)
    frame["q_final"] = inverse / inverse.groupby(frame["race_id"]).transform("sum")
    frame["top3_final"] = frame.groupby("race_id")["q_final"].transform(_top3)
    return frame


def _top3(win: pd.Series) -> np.ndarray:
    """1レースの3着以内の確率（確定の単勝の無い馬は NaN のまま）。"""
    result = np.full(len(win), np.nan)
    known = win.notna().to_numpy()
    if known.sum() >= 3:
        result[known] = harville_top3(win.to_numpy()[known])
    return result


def _categories(features: pd.DataFrame) -> pd.DataFrame:
    """文字の列を種類の列に直す（2つの表をつないだあとに直すので、種類の並びが表ごとにずれない）。"""
    for name in features.columns[features.dtypes.astype(str).isin(["str", "object", "string"])]:
        features[name] = features[name].astype("category")
    return features
