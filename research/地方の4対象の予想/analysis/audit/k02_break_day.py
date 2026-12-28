"""こわす試験2: ある日のファイナルの発走以後の結果（地方の全競馬場と中央）を全部でたらめにして、材料の表から作り直しても、その日の材料と買い目が変わらないか。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/k02_break_day.py" 2023-08-05

- 事実表の、その日のファイナルと、次の日より後の全部のレースの着順・時計・通過順・上がり・人気・確定オッズを、レースの中で入れ替える。
- 同じ日の、ファイナルより前の高知のレースはこわさない（買う時刻に結果が出ている）。ほかの競馬場の同じ日のレースはこわす。
- その表から k01_table を作り直し、その日のファイナルの行の材料（使っている列）と、買い目を比べる。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kochi_replay as replay  # noqa: E402
import common  # noqa: E402
import k01_table  # noqa: E402
import linear_model  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import past_runs  # noqa: E402

RESULTS = ["finish", "finish_time", "time_diff", "corner1", "corner2", "corner3", "corner4", "first_corner_rank", "last3f", "last3f_rank", "popularity", "win_odds"]
FOLDER = replay.base.REPORTS / "audit" / "こわした表"
KEYS = ["race_id", "horse_no"]


def broken(path: Path, day: str, final_no: int, columns: list[str]) -> pd.DataFrame:
    facts = pd.read_parquet(path, columns=columns)
    later = (facts["race_date"] >= day) & ~((facts["race_date"] == day) & (facts["venue_code"] == replay.here.KOCHI) & (facts["race_no"] < final_no))
    ran = facts["ran"].astype(bool) & (facts["win_odds"] > 0)          # 取消・除外の馬の空の値を、走った馬に移さない（顔ぶれが変わってしまう。除外の扱いは別に数える）
    return replay.shuffled(facts, [name for name in RESULTS if name in columns], (later & ran).to_numpy())


def rebuilt(day: str, final_no: int) -> Path:
    """こわした事実表から作った、材料の表。"""
    needed = list(dict.fromkeys([*k01_table.RAW_COLUMNS, *past_runs._COLUMNS.replace(" ", "").split(","), "abnormal", "venue_code"]))
    folder = FOLDER / day          # 日ごとに分ける（2つ同時に流しても、同じファイルを取り合わない）
    folder.mkdir(parents=True, exist_ok=True)
    facts, jra, out = folder / "facts.parquet", folder / "facts-jra.parquet", folder / "table.parquet"
    kept = common.FACTS, past_runs.base, replay.here.table_file
    broken(common.FACTS, day, final_no, needed).to_parquet(facts, index=False)
    broken(replay.base.DATA / "facts-jra.parquet", day, final_no, needed).to_parquet(jra, index=False)
    common.FACTS, past_runs.base, replay.here.table_file = facts, SimpleNamespace(DATA=folder), lambda *_: out
    try:
        k01_table.main()
    finally:
        common.FACTS, past_runs.base, replay.here.table_file = kept
        facts.unlink()
        jra.unlink()
    return out


def material_gaps(then: pd.DataFrame, now: pd.DataFrame, race: str) -> dict[str, int]:
    """使っている材料の列ごとの、値の違う馬の数（結果の列は除く）。"""
    names = [name for name in linear_model.needed() if name not in ("finish", "win_odds", "ran", *KEYS)]
    left, right = [table[table["race_id"] == race].set_index("horse_no")[names].sort_index() for table in (then, now)]
    if list(left.index) != list(right.index):
        return {"馬の顔ぶれ": len(set(left.index) ^ set(right.index))}
    same = (left == right) | (left.isna() & right.isna()) | np.isclose(left.select_dtypes("number").reindex(columns=names).astype(float), right.select_dtypes("number").reindex(columns=names).astype(float), equal_nan=False)
    return {name: int(count) for name, count in (~same).sum().items() if count}


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    races = pd.read_parquet(replay.base.DATA / "races.parquet")
    finals = races[(races["target"] == replay.here.TARGET) & (races["date"] < replay.base.FINAL_FROM)]
    now, kept = pd.read_parquet(replay.here.table_file()), replay.saved()
    for day in sys.argv[1:]:
        race = finals[finals["date"] == day].iloc[0]
        path = rebuilt(day, int(race["race_no"]))
        gaps = material_gaps(pd.read_parquet(path), now, race["race_id"])
        made = replay.bets_of(path, day[:4], day.replace("-", ""))
        path.unlink()
        path.parent.rmdir()
        before = [one for one in finals.loc[(finals["date"] >= f"{day[:4]}-01-01") & (finals["date"] <= day), "race_id"]]
        wrong = replay.different(made[made["race_id"].isin(before)], kept[kept["race_id"].isin(before)])
        later = replay.different(made[made["race_id"].str[:4].eq(day[:4]) & ~made["race_id"].isin(before)], kept[kept["race_id"].str[:4].eq(day[:4]) & ~kept["race_id"].isin(before)])
        print(f"{day}: 材料の違い {gaps or 'なし'}・その日までの {len(before)} レースで買い目の違うもの {len(wrong)}（その日 {race['race_id'] in wrong}）・その日より後で違うもの {len(later)}（こわした過去走を使うので、違って当たり前）", flush=True)


if __name__ == "__main__":
    main()
