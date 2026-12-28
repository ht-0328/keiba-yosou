"""方式ごとの判断を、台帳に足す前の形（作業/判断/<方式>-<対象>-K<分>.json）で書き、読む部品。

決めた方式は、記録の初日より前（最後の評価の期間）の買い目と、判断したレースの一覧も 作業/照合/ に書く。研究で保存した買い目と同じかを p09_compare.py が比べる。
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import pandas as pd

import places
import base
import decision
import odds
from race_record import RaceRecord

NO_REASON, CANCELLED = "判断に要る表（オッズ・発売・結果）がそろわない", "9"
PAST = places.WORK / "照合"
PAST_COLUMNS = ["race_id", "date", "kind", "ticket", "a", "b", "c", "stake"]


def records(races: Mapping[str, str], made: Iterable[decision.Decision], missing: Mapping[str, str], start: str = places.START) -> list[RaceRecord]:
    """``races``（race_id → 開催日）のうち、記録の初日からあとの全レース。判断が無いレースも「作れない」で残し、集計から消さない。"""
    decided = {one.race_id: one for one in made}
    wanted = {race: date for race, date in races.items() if date >= start}
    return [RaceRecord.of(decided[race], date) if race in decided else RaceRecord.failed(race, date, missing.get(race, NO_REASON)) for race, date in sorted(wanted.items())]


def past_bets(races: Mapping[str, str], made: Iterable[decision.Decision], start: str = places.START) -> pd.DataFrame:
    """記録の初日より前のレースの買い目（1行 = 1点）。研究で保存した買い目と比べるための表。"""
    rows = [(one.race_id, races[one.race_id], one.kind, bet[0], *map(int, bet[1:])) for one in made if races.get(one.race_id, start) < start for bet in one.bets]
    return pd.DataFrame(rows, columns=PAST_COLUMNS)


def past_races(races: Mapping[str, str], made: Iterable[decision.Decision], start: str = places.START) -> list[str]:
    """記録の初日より前のレースのうち、判断したもの（買った・見送ったの両方）。作り直した範囲を、比べる側に伝える。"""
    return sorted(one.race_id for one in made if races.get(one.race_id, start) < start)


def path_of(method: str, target: str, minutes: int, folder: Path = places.DECISIONS) -> Path:
    return folder / f"{method}-{target}-K{minutes}.json"


def clear(target: str = "*", only: str = "*", keep: str = "", folder: Path = places.DECISIONS, minutes: int | None = None) -> None:
    """前の回に書いた判断のファイルを消す（今回は作られなかった方式の、古い判断を台帳に足さないため）。``only`` はその方式だけ、``keep`` はその方式を残す、``minutes`` はその分前だけ。"""
    for path in folder.glob(f"{only}-{target}-K{minutes or '*'}.json"):
        if not keep or not path.name.startswith(f"{keep}-"):
            path.unlink()


def merged(path: Path, found: list[RaceRecord], only: Collection[str]) -> list[RaceRecord]:
    """同じファイルにもうある、ほかのレースの記録に、今回の記録を足した並び（レースの順）。"""
    kept = [RaceRecord.read(one) for one in json.loads(path.read_text(encoding="utf-8")) if one["race_id"] not in only] if path.exists() else []
    return sorted([*kept, *found], key=lambda one: one.race_id)


def save(method: str, target: str, minutes: int, made: Iterable[decision.Decision], missing: Mapping[str, str], only: Collection[str] | None = None) -> None:
    """``only`` を渡すと、そのレースの記録だけを作り、同じファイルにもうある、ほかのレースの記録に足す（届いた分の版が、月ごとに分けて書くため）。"""
    races, made = odds.races(target, "最後"), list(made)
    days = {race: day for race, day in zip(races["race_id"], races["date"]) if only is None or race in only}
    stopped = {race: "中止" for race in races.loc[races["stage"] == CANCELLED, "race_id"]}
    found = records(days, made, dict(missing) | stopped)
    path = path_of(method, target, minutes)
    path.parent.mkdir(parents=True, exist_ok=True)
    if only is not None:
        found = merged(path, found, only)
    path.write_text(json.dumps([one.saved() for one in found], ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    if method == places.MAIN_METHOD:
        PAST.mkdir(parents=True, exist_ok=True)
        past_bets(days, made).to_parquet(PAST / f"{target}-K{minutes}.parquet", index=False)
        (PAST / f"{target}-K{minutes}-判断したレース.json").write_text(json.dumps(past_races(days, made)), encoding="utf-8", newline="\n")
    kinds = [one.kind for one in found]
    print(f"{method}・{target}・K{minutes}: " + "・".join(f"{kind} {kinds.count(kind)}" for kind in dict.fromkeys(kinds)) if found else f"{method}・{target}・K{minutes}: 新しいレースなし", flush=True)


def read_all(folder: Path = places.DECISIONS) -> list[tuple[str, str, int, list[RaceRecord]]]:
    """（方式, 対象, 分前, 判断の並び）を全部。"""
    out = []
    for path in sorted(folder.glob("*.json")):
        method, target, minutes = path.stem.rsplit("-", 2)
        if target not in base.TARGETS:
            raise ValueError(f"対象の名前が分からないファイル: {path.name}")
        out.append((method, target, int(minutes[1:]), [RaceRecord.read(one) for one in json.loads(path.read_text(encoding="utf-8"))]))
    return out
