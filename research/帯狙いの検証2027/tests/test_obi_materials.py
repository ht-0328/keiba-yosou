"""新しい材料（強さと対戦・馬場傾向・展開とコース・調教の比べ・時計）が、そのレースより後の結果を使っていないことのテスト。架空のデータだけを使う。

試し方は「未来を消す」: そのレースの買い目を決める時点で見えていた形の表から材料を作り直し、全部の表から作った値と**完全に同じ**（1ビットも違わない）ことを見る。
小さい差も許さないのは、前の走の合計を「累計 − 今回の値」で出すと、丸めの誤差に今回の結果が残り、木のモデルがそれを読めるため。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 帯狙いの検証2027.cycles import bias_materials, pace_course_materials, rating_materials, speed_materials, training_materials
from 帯狙いの検証2027.cycles.harville_top3 import harville_places, harville_top3
from 帯狙いの検証2027.cycles.material_parts import earlier_mean, sum_before
from 帯狙いの検証2027.cycles.material_runs import KNOWN_MINUTES, RESULT_COLUMNS, blinded, prepared

_BUILDERS = {"強さ": rating_materials.rating_materials, "馬場": bias_materials.bias_materials, "展開コース": pace_course_materials.pace_course_materials}
_DAYS, _RACES, _FIELD, _HORSES = 24, 8, 9, 200
_VENUES = ("05", "09")


def _raw_runs(seed: int = 7) -> pd.DataFrame:
    """架空の出走の表（2つの競馬場・1日 8レース・9頭立て・1頭は1日1回。時計は 0.1 きざみ）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(_DAYS):
        date = pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * (day // 2) + day % 2)
        # 1頭は1日に1回だけ走る（その日の出走馬を、重ならないようにレースへ分ける）。
        entries = iter(rng.permutation(_HORSES)[: len(_VENUES) * _RACES * _FIELD].reshape(-1, _FIELD))
        for venue in _VENUES:
            for race_no in range(1, _RACES + 1):
                surface, distance = ("芝", 1600) if race_no % 2 else ("ダート", 1800)
                finish = rng.permutation(_FIELD) + 1
                corner = rng.permutation(_FIELD) + 1
                odds = np.round(rng.uniform(1.5, 80.0, _FIELD), 1)
                first3f, last3f_race = round(float(rng.uniform(34.0, 37.0)), 1), round(float(rng.uniform(34.0, 38.0)), 1)
                for slot, horse in enumerate(next(entries)):
                    rows.append({
                        "race_id": f"{date:%Y%m%d}{venue}0101{race_no:02d}", "race_date": f"{date:%Y-%m-%d}", "post": f"{9 + race_no // 2:02d}{30 * (race_no % 2) + 5:02d}",
                        "venue_code": venue, "race_no": race_no, "surface": surface, "distance_m": distance, "condition_order": int(rng.integers(0, 4)), "class_order": 3,
                        "field_size": _FIELD, "first3f": first3f, "last3f_race": last3f_race, "horse_no": slot + 1, "horse_id": f"H{horse:03d}", "win_odds": float(odds[slot]),
                        "popularity": int(np.argsort(np.argsort(odds))[slot]) + 1, "ran": True, "finish": int(finish[slot]), "finish_time": round(float(rng.uniform(95.0, 115.0)), 1),
                        "time_diff": round(float(rng.uniform(0.0, 3.0)), 1), "corner1": int(corner[slot]), "corner2": int(corner[slot]), "corner3": int(corner[slot]),
                        "corner4": int(corner[(slot + 1) % _FIELD]), "last3f": round(float(rng.uniform(33.0, 39.0)), 1), "style_order": int(rng.integers(1, 5)),
                        "place_payout": int(rng.integers(0, 500)),
                    })
    return pd.DataFrame(rows)


def _late_races(raw: pd.DataFrame, count: int = 4) -> list[str]:
    """試すレース（後ろのほうの日の、3レース目から先）。"""
    late = raw[(raw["race_date"] >= "2024-03-01") & (raw["race_no"] >= 3)]
    return list(np.random.default_rng(3).choice(late["race_id"].unique(), size=count, replace=False))


def _same(one: pd.DataFrame, other: pd.DataFrame) -> list[str]:
    """値が完全には同じでない列の名前。"""
    return [column for column in one.columns if not np.array_equal(one[column].to_numpy(dtype=float), other[column].to_numpy(dtype=float), equal_nan=True)]


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_未来を消しても_材料は1ビットも変わらない(name: str) -> None:
    raw = _raw_runs()
    runs = prepared(raw)
    full = _BUILDERS[name](runs)
    for race_id in _late_races(raw):
        cut = prepared(blinded(raw, race_id))
        again = _BUILDERS[name](cut)[(cut["race_id"] == race_id).to_numpy()]
        assert _same(again, full[(runs["race_id"] == race_id).to_numpy()]) == [], (name, race_id)


def test_未来を消した表は_先のレースの結果を持たない() -> None:
    raw = _raw_runs()
    race_id = _late_races(raw)[0]
    cut = prepared(blinded(raw, race_id))
    target = cut.loc[cut["race_id"] == race_id, "when"].iloc[0]
    unknown = cut[cut["when"] > target - pd.Timedelta(minutes=KNOWN_MINUTES)]
    assert cut["when"].max().normalize() == target.normalize()
    assert len(unknown) >= _FIELD and unknown[[name for name in RESULT_COLUMNS if name in cut.columns]].isna().all().all()


def test_時計の材料は_その走より前の走の指数だけから作る() -> None:
    raw = _raw_runs()
    runs = prepared(raw)
    figure = np.round(np.random.default_rng(11).normal(50.0, 10.0, len(runs)), 1)
    full = speed_materials.speed_materials(runs, figure)
    by_key = pd.Series(figure, index=pd.MultiIndex.from_frame(runs[["race_id", "horse_no"]]))
    for race_id in _late_races(raw):
        cut = prepared(blinded(raw, race_id))
        known = by_key.reindex(pd.MultiIndex.from_frame(cut[["race_id", "horse_no"]])).to_numpy()
        again = speed_materials.speed_materials(cut, np.where(cut["finish"].notna().to_numpy(), known, np.nan))
        assert _same(again[(cut["race_id"] == race_id).to_numpy()], full[(runs["race_id"] == race_id).to_numpy()]) == [], race_id


def _training_table(runs: pd.DataFrame) -> pd.DataFrame:
    """馬の走の表に、架空の調教の列（0.1 きざみ。ところどころ欠け）を付ける。"""
    rng = np.random.default_rng(5)
    table = runs[["race_id", "horse_no", "horse_id", "when", "finish"]].copy()
    for metric in training_materials.METRICS:
        values = np.round(rng.uniform(11.5, 14.5, len(table)), 1)
        table[metric] = np.where(rng.random(len(table)) < 0.15, np.nan, values)
    return table


def test_調教の比べは_そのレースの着順を変えても1ビットも変わらない() -> None:
    table = _training_table(prepared(_raw_runs()))
    full = training_materials.training_materials(table)
    for race_id in _late_races(_raw_runs()):
        target = (table["race_id"] == race_id).to_numpy()
        when = table.loc[target, "when"].iloc[0]
        cut = table[table["when"] <= when].copy()
        cut["finish"] = cut["finish"].astype(float).where(cut["when"] < when)
        again = training_materials.training_materials(cut)
        assert _same(again[(cut["race_id"] == race_id).to_numpy()], full[target]) == [], race_id


def test_累計から今回を引く形は_丸めの誤差に今回の値が残る() -> None:
    """直す前の書き方（累計 − 今回の値）だと、今回の値を変えただけで「前の行の合計」が変わることがある。``sum_before`` は変わらない。"""
    rng = np.random.default_rng(1)
    values = pd.Series(np.round(rng.uniform(11.5, 14.5, 4000), 1))
    keys = pd.Series(rng.integers(0, 200, 4000))
    changed = values.copy()
    last = keys.groupby(keys).cumcount(ascending=False) == 0
    changed[last] = 0.0

    def leaky(series: pd.Series) -> np.ndarray:
        return (series.groupby(keys, sort=False).cumsum() - series).to_numpy()

    assert not np.array_equal(leaky(values)[last.to_numpy()], leaky(changed)[last.to_numpy()])
    assert np.array_equal(sum_before(values, keys).to_numpy()[last.to_numpy()], sum_before(changed, keys).to_numpy()[last.to_numpy()])


def test_前の行の合計は_最初の行が0で_自分を入れない() -> None:
    values, keys = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0]), pd.Series(["a", "b", "a", "a", "b"])
    assert sum_before(values, keys).tolist() == [0.0, 0.0, 1.0, 5.0, 2.0]


def test_前の日までの平均は_同じ日の値を入れない() -> None:
    frame = pd.DataFrame({"course": ["x"] * 5, "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"]),
                          "value": [1.0, 3.0, 5.0, 7.0, 100.0]})
    mean = earlier_mean(frame, ["course"], "value")
    assert np.isnan(mean[0]) and np.isnan(mean[1]) and mean[2] == 2.0 and mean[3] == 3.0 and mean[4] == 3.0


def test_2着と3着の確率は_それぞれ合計が1で_3着以内の確率と合う() -> None:
    win = np.array([0.4, 0.25, 0.2, 0.1, 0.05])
    second, third = harville_places(win)
    assert second.sum() == pytest.approx(1.0) and third.sum() == pytest.approx(1.0)
    assert np.allclose(harville_top3(win), win + second + third)
    assert second[0] == pytest.approx(0.4 * (0.25 / 0.75 + 0.2 / 0.8 + 0.1 / 0.9 + 0.05 / 0.95))


def test_漏れのある書き方に戻すと_未来を消す試験が見つける(monkeypatch: pytest.MonkeyPatch) -> None:
    """調教の比べを「累計 − 今回の値」の書き方に戻すと、そのレースの着順を消しただけで値が変わる（この試験に、漏れを見つける力があることの確かめ）。"""
    monkeypatch.setattr(training_materials, "sum_before", lambda values, keys: values.groupby(keys, sort=False).cumsum() - values)
    table = _training_table(prepared(_raw_runs()))
    full = training_materials.training_materials(table)
    changed = set()
    for race_id in _late_races(_raw_runs(), count=12):
        target = (table["race_id"] == race_id).to_numpy()
        when = table.loc[target, "when"].iloc[0]
        cut = table[table["when"] <= when].copy()
        cut["finish"] = cut["finish"].astype(float).where(cut["when"] < when)
        changed.update(_same(training_materials.training_materials(cut)[(cut["race_id"] == race_id).to_numpy()], full[target]))
    assert any(name.endswith("好走時との差") for name in changed)
