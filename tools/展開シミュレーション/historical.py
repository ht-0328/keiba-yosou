"""年ごとに学習外で作った展開の予測を、過去レースの表示に使う。

現在のモデルで過去を予測し直さない。元DBから使うのはレースの識別情報と
馬番・馬名・馬IDだけで、当該レースの着順や実測タイムは入力にしない。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from 共通 import card, db, keys
from yosou.race_development.feature import GroupForecast
from yosou.race_development.repository import OutOfSampleRepository
from yosou.race_development.workflow import DevelopmentForecast
from yosou.shared.dataset import HORSE_ID, RACE_ID
from yosou.shared.feature import PredictionTiming

from 展開シミュレーション.race_source import forecast_to_race


DEFAULT_OOS_ROOT = Path(__file__).resolve().parents[2] / "reports" / "展開から着順を予想" / "out_of_sample"
_HORSE_COLUMNS = {
    "p_leader": "先頭の確率", "p_front": "先団の確率", "p_middle": "中団の確率", "p_back": "後方の確率",
    "corner4_pred": "4コーナーの位置の予測", "closing_pred": "上がりの速さの予測", "p_win": "1着の確率",
}


def load_historical_race(race_id: str, timing: str = "day_before") -> dict:
    """同じ年・同じ時点の前半・後半・着順の学習外予測をそろえて読む。

    ``OutOfSampleRepository`` の年別予測は、その年より前だけで学習したもの。
    ただし過去検証用データには、当時の出走予定馬や前日オッズの断面がなく、
    実際の出走馬と確定オッズ等を代用する制限がある。当時保存した予測ではない。
    足りない組や馬の予測を、別の時点や実際の結果から補うことはしない。
    """
    keys.split_rid(race_id)
    selected = PredictionTiming.parse(timing)
    repository = OutOfSampleRepository(DEFAULT_OOS_ROOT)
    groups = {name: _race_group(repository, name, selected, race_id) for name in ("early", "late", "finish")}
    early, late, finish = (groups[name] for name in ("early", "late", "finish"))
    horse_ids = set(early.horses[HORSE_ID].astype(str))
    if any(set(group.horses[HORSE_ID].astype(str)) != horse_ids for group in (late, finish)):
        raise ValueError("前半・後半・着順の予測の出走馬が一致しません")
    horse_keys = [RACE_ID, HORSE_ID]
    horses = early.horses.merge(late.horses, on=horse_keys, validate="one_to_one").merge(
        finish.horses[horse_keys + ["p_win"]], on=horse_keys, validate="one_to_one",
    )
    with db.open_db() as con:
        header = card.race_header(con, race_id)
        entries = card.entry_identities(con, race_id)
    identities = pd.DataFrame(entries, columns=["hid", "馬番", "馬名"]).rename(columns={"hid": HORSE_ID})
    identities[HORSE_ID] = identities[HORSE_ID].astype(str)
    horses = horses.merge(identities, on=HORSE_ID, how="left", validate="one_to_one")
    numbers = pd.to_numeric(horses["馬番"], errors="coerce")
    if horses["馬名"].isna().any() or numbers.isna().any() or (numbers <= 0).any():
        raise ValueError("学習外予測の馬に対応する馬番・馬名がありません")
    race = early.races.rename(columns={"p_slow": "スローの確率", "p_even": "平均の確率", "p_high": "ハイの確率"})
    forecast = DevelopmentForecast(race_id, selected, horses.rename(columns=_HORSE_COLUMNS), race, pd.DataFrame())
    result = forecast_to_race(header, forecast)
    result.pop("going", None)  # 結果側の馬場を、当時の予想材料のように表示しない。
    result.pop("post_time", None)
    result["historical"] = True
    result["historical_note"] = (
        "対象年より前だけで学習した年別の学習外予測です。当時保存した予測ではありません。"
        "過去検証では実際の出走馬を用い、前日・当日は確定オッズ等を代用する制限があります。"
        "馬番は表示上の識別にだけ使います。"
    )
    return result


def _race_group(repository: OutOfSampleRepository, name: str, timing: PredictionTiming, race_id: str) -> GroupForecast:
    saved = repository.stored(name, timing, int(race_id[:4]))
    if saved is None:
        raise FileNotFoundError(f"{race_id[:4]}年・{timing.label}の{name}の学習外予測がありません")
    horses = saved.horses.loc[saved.horses[RACE_ID].astype(str) == race_id].copy()
    races = saved.races.loc[saved.races[RACE_ID].astype(str) == race_id].copy()
    if horses.empty or (name == "early" and len(races) != 1):
        raise LookupError(f"{race_id}の{name}の学習外予測がありません")
    horses[HORSE_ID] = horses[HORSE_ID].astype(str)
    return GroupForecast(horses, races)
