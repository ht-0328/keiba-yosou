"""発走前の展開予測を、シミュレーションへ渡す JSON の形に直す。

元DB は共通の読み取り専用接続を使う。予測の記録は一時フォルダに置き、
今週の予想や既存の予測アーカイブを書き換えない。
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from 共通 import card, db, keys
from yosou.race_development.workflow import DevelopmentForecast, DevelopmentPredictionWorkflow
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import TimingChooser


DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "reports" / "展開から着順を予想" / "models"
_JST = timezone(timedelta(hours=9))
_PRE_RACE_STATES = frozenset({"出走馬名表", "出馬表"})
_HORSE_COLUMNS = {
    "leader": "先頭の確率", "front": "先団の確率", "middle": "中団の確率", "back": "後方の確率",
    "corner4": "4コーナーの位置の予測", "closing": "上がりの速さの予測", "win": "1着の確率",
}


def load_race(race_id: str, timing: str | None = None, db_path: Path | None = None,
              models_root: Path | None = None) -> dict:
    """発走前の1レースを、保存済みの展開モデルで予測する。

    ``timing`` は木曜・前日・当日、または thursday・day_before・race_day。
    省略時は発表済みの材料から時点を選び、そのモデルが無ければ古い時点を試す。
    明示した時点を、未発表の材料や別の時点で代用することはしない。

    過去・発走済み・成績が入ったレースは受け付けない。現行モデルには過去の
    結果が学習済みの場合があり、元DBのオッズも確定値へ上書きされるためである。
    過去の検証には事前保存した予測、または対象日より前だけで学んだモデルが要る。
    """
    keys.split_rid(race_id)
    requested = PredictionTiming.parse(timing) if timing is not None else None
    with db.open_db(db_path) as con:
        header = card.race_header(con, race_id)
        _require_before_start(header)
        available = TimingChooser().choose(con, race_id)
    if requested is not None and not available.timing.is_at_or_after(requested):
        raise ValueError(f"{requested.label}の材料がまだ揃っていません。{available.reason}")
    candidates = [requested] if requested is not None else list(reversed([
        each for each in PredictionTiming if available.timing.is_at_or_after(each)
    ]))
    root = Path(models_root) if models_root is not None else DEFAULT_MODELS
    last_error: FileNotFoundError | None = None
    with TemporaryDirectory(prefix="keiba-race-replay-") as archive:
        workflow = DevelopmentPredictionWorkflow(root, Path(archive), db_path)
        for selected in candidates:
            try:
                forecast = workflow.run(race_id, selected)
            except FileNotFoundError as error:
                if requested is not None:
                    raise
                last_error = error
                continue
            result = forecast_to_race(header, forecast)
            result["timing_note"] = available.reason
            if selected != available.timing:
                result["timing_note"] += f"。学習済みモデルのある{selected.label}を使用"
            return result
    labels = "・".join(each.label for each in candidates)
    raise FileNotFoundError(f"予測できる展開モデル（{labels}）がありません: {root}。先に展開モデルを学習してください") from last_error


def forecast_to_race(header: dict[str, Any], forecast: DevelopmentForecast) -> dict:
    """既存の予測をJSON値だけへ直す。結果の列は参照しない。

    ``front`` は先頭も含む先団の確率。``corner4`` と ``closing`` は順位を
    0〜1にした回帰値で、表示範囲に収める。タイムや実際の走行位置ではない。
    馬番未定の馬には、既知の番号と重ならない仮番号を名前順で付ける。
    """
    table = forecast.horses
    if len(table) < 2:
        raise ValueError("シミュレーションには出走する馬が2頭以上必要です")
    if len(forecast.race) != 1:
        raise ValueError("レースの予測が1行ではありません")
    numbers, provisional = _horse_numbers(table)
    horses = []
    for index, (_, row) in enumerate(table.iterrows()):
        horse = {"no": numbers[index], "name": str(row["馬名"])}
        for name, column in _HORSE_COLUMNS.items():
            value = _finite(row[column], column)
            if name in ("corner4", "closing"):
                value = min(1.0, max(0.0, value))
            elif not 0.0 <= value <= 1.0:
                raise ValueError(f"{column}が0〜1の範囲ではありません")
            horse[name] = value
        position = _probabilities([horse["front"], horse["middle"], horse["back"]], "序盤の位置")
        horse.update(zip(("front", "middle", "back"), position))
        horses.append(horse)
    for field in ("leader", "win"):
        normalized = _probabilities([horse[field] for horse in horses], field)
        for horse, value in zip(horses, normalized):
            horse[field] = value
    race = forecast.race.iloc[0]
    course = str(header["コース"])
    surface = "障害" if course.startswith("障") else "芝" if course.startswith("芝") else "ダート" if course.startswith("ダ") else course
    result = {
        "race_id": forecast.race_id, "date": str(header["日付"])[:10], "venue": str(header["競馬場"]),
        "race_no": int(header["R"]), "title": str(header["レース名"] or header["クラス"]),
        "surface": surface, "distance": int(header["距離"]), "timing": forecast.timing.value,
        "pace": _probabilities([race["スローの確率"], race["平均の確率"], race["ハイの確率"]], "ペース"),
        "horses": sorted(horses, key=lambda horse: horse["no"]), "provisional": provisional,
        "course": course, "going": str(header.get("馬場", "未発表")), "post_time": str(header.get("発走", "")),
    }
    for column, field in (("前半タイム（秒）", "first3f_seconds"), ("後半タイム（秒）", "last3f_seconds")):
        if column in race and pd.notna(race[column]):
            result[field] = _finite(race[column], column)
    return result


def _horse_numbers(table: pd.DataFrame) -> tuple[list[int], bool]:
    raw = pd.to_numeric(table["馬番"], errors="coerce")
    known = [int(value) for value in raw if pd.notna(value) and value > 0 and float(value).is_integer()]
    if len(known) != len(set(known)):
        raise ValueError("予測の馬番が重複しています")
    used = set(known)
    numbers = [int(value) if pd.notna(value) and value > 0 and float(value).is_integer() else 0 for value in raw]
    missing = sorted((index for index, number in enumerate(numbers) if number == 0), key=lambda index: str(table.iloc[index]["馬名"]))
    next_number = 1
    for index in missing:
        while next_number in used:
            next_number += 1
        numbers[index] = next_number
        used.add(next_number)
    return numbers, bool(missing)


def _finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}の予測がありません") from error
    if not math.isfinite(number):
        raise ValueError(f"{label}の予測がありません")
    return number


def _probabilities(values: list[Any], label: str) -> list[float]:
    numbers = [_finite(value, label) for value in values]
    if any(value < 0.0 or value > 1.0 for value in numbers) or sum(numbers) <= 0:
        raise ValueError(f"{label}の確率が不正です")
    total = sum(numbers)
    return [value / total for value in numbers]


def _require_before_start(header: dict[str, Any]) -> None:
    now = datetime.now(_JST)
    day = str(header["日付"])[:10]
    post = str(header.get("発走", "") or "")
    passed = day < now.date().isoformat()
    if day == now.date().isoformat():
        passed = not post or datetime.fromisoformat(f"{day}T{post}").replace(tzinfo=_JST) <= now
    if header.get("状態") not in _PRE_RACE_STATES or passed:
        raise ValueError("過去・発走済みのレースは現在のモデルで再予測しません。事前に保存した予測か、対象日より前だけで学んだモデルを使ってください")
