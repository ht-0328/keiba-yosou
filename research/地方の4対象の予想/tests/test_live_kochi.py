"""本番の高知ファイナルの部品（analysis/live/live_kochi.py・kochi_*.py）。作り物のデータだけで確かめる。"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "live"):
    sys.path.insert(0, str(folder))
sys.path.append(str(ANALYSIS / "single"))          # 後ろに足す（同じ名前の places は、並行記録のものを使う。aimed_kochi.py と同じ）

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import aimed_kochi  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import drift_features  # noqa: E402
import kochi_day  # noqa: E402
import kochi_materials  # noqa: E402
import kochi_models  # noqa: E402
import live_kochi  # noqa: E402
import a01_features  # noqa: E402
import common  # noqa: E402
import money  # noqa: E402
import past_runs  # noqa: E402
from arrival import Arrival  # noqa: E402
from live_race import LiveRace  # noqa: E402
from material import Material  # noqa: E402

RACE = "2026122954120412"


def entry(**columns) -> pd.DataFrame:
    """3頭の出馬表の行（事実表の列のうち、重ねる部品が触るものだけ）。"""
    table = pd.DataFrame({"race_id": RACE, "horse_no": [1, 2, 3], "abnormal": ["0", "0", "0"], "abnormal_name": ["", "", ""], "ran": [True, True, True],
                          "body_weight": pd.array([pd.NA] * 3, dtype="Int32"), "weight_change": pd.array([pd.NA] * 3, dtype="Int32"),
                          "jockey_code": ["05001", "05002", "05003"], "jockey": ["甲", "乙", "丙"], "jockey_change": ["同じ", "同じ", "乗り替わり"]})
    return table.assign(**columns)


def test_読み足す最初の日は_写しの次の日で_確かめのときは判断する日():
    assert kochi_day.first_missing("2026-12-29", "2026-12-28") == "2026-12-29"
    assert kochi_day.first_missing("2026-12-29", "2026-12-26") == "2026-12-27"          # 朝の準備が抜けた日の分も、元DB から足す
    assert kochi_day.first_missing("2026-12-26", "2026-12-28") == "2026-12-26"          # 過去のレースの確かめ: 写しの、その日からの行は使わない


def test_結果の入った行は_出馬表の時点の行に戻す():
    rows = entry(abnormal=["0", "3", "1"], abnormal_name=["", "競走除外", "出走取消"], ran=[True, False, False], finish=[1, 0, 0], win_odds=[2.5, 9.9, 0.0], popularity=[1, 2, 0],
                 time_diff=[-0.2, 0.0, 0.0], corner4=[3, 0, 0], style=["先行", "不明", "不明"], win_payout=[250, 0, 0])
    hidden = kochi_day.with_results_hidden(rows)
    assert hidden["finish"].isna().all() and hidden["win_odds"].isna().all() and hidden["popularity"].isna().all() and hidden["corner4"].isna().all()
    assert hidden["time_diff"].tolist() == [0.0, 0.0, 0.0] and hidden["style"].tolist() == ["不明"] * 3 and hidden["win_payout"].tolist() == [0, 0, 0]
    assert hidden["ran"].tolist() == [True, True, False]          # 競走除外は買う時刻には出走馬。出走取消は発売の前に抜ける
    assert hidden["abnormal"].tolist() == ["0", "0", "1"]
    assert rows["finish"].tolist() == [1, 0, 0]                   # 渡した表は変えない


def test_馬体重は_発表のある馬だけ重ね_000と999は発表なしとして扱う():
    rows = kochi_day.with_weights(entry(), [("01", "469", "+", "001"), ("02", "000", " ", "000"), ("03", "512", "-", "005"), ("xx", "500", "+", "002")])
    assert rows["body_weight"].tolist()[0] == 469 and pd.isna(rows["body_weight"].tolist()[1]) and rows["body_weight"].tolist()[2] == 512
    assert rows["weight_change"].tolist()[0] == 1 and rows["weight_change"].tolist()[2] == -5
    same = kochi_day.with_weights(entry(), [("01", "470", " ", "000"), ("02", "480", " ", "999")])
    assert same["weight_change"].tolist()[0] == 0 and pd.isna(same["weight_change"].tolist()[1])          # 増減なしは 0。初出走などは空のまま


def test_取消の発表のあった馬は走らない馬にし_騎手変更は_あとの発表を重ねる():
    gone = kochi_day.with_scratches(entry(), [("02",), ("  ",)])
    assert gone["ran"].tolist() == [True, False, True] and gone["abnormal"].tolist() == ["0", "1", "0"]
    riders = kochi_day.with_jockeys(entry(), [("01", "05009", "丁"), ("01", "05010", "戊"), ("02", "05002", "乙"), ("09", "05011", "己")])
    assert riders["jockey_code"].tolist() == ["05010", "05002", "05003"] and riders["jockey"].tolist() == ["戊", "乙", "丙"]
    assert riders["jockey_change"].tolist() == ["乗り替わり", "同じ", "乗り替わり"]          # 同じ騎手への「変更」は、乗り替わりにしない


def stored_facts(folder: Path) -> Path:
    """事実表の写しの代わり（2行）。"""
    stored = folder / "facts.parquet"
    duckdb.connect().execute(f"""COPY (SELECT * FROM (VALUES ('a', '2026-12-25', 1, 1.5), ('b', '2026-12-28', 2, NULL)) AS t(race_id, race_date, horse_no, win_odds)) TO '{stored.as_posix()}' (FORMAT parquet)""")
    return stored


def test_その日の事実表は_写しの前の日までの行に_足す行を写しと同じ型で足す(tmp_path: Path):
    stored = stored_facts(tmp_path)
    extra = pd.DataFrame({"win_odds": [None], "horse_no": ["7"], "race_date": ["2026-12-28"], "race_id": ["c"], "ほかの列": [1]})          # 列の並びも型も違う
    folder = kochi_day.gather(stored, extra, "2026-12-28", tmp_path / "day" / "facts-test")          # 写しに、その日からの行がある（過去のレースの確かめ）
    table = pd.read_parquet(folder).sort_values("race_id").reset_index(drop=True)          # a01_features は、フォルダをそのまま読む
    assert table["race_id"].tolist() == ["a", "c"] and list(table.columns) == ["race_id", "race_date", "horse_no", "win_odds"]
    assert table["horse_no"].tolist() == [1, 7]
    found = duckdb.connect().execute(f"select race_id, horse_no from '{kochi_materials.all_files(folder).as_posix()}' order by race_id").fetchall()
    assert found == [("a", 1), ("c", 7)]
    with pytest.raises(ValueError, match="列が無い"):
        kochi_day.gather(stored, extra.drop(columns="win_odds"), "2026-12-28", tmp_path / "day" / "facts-bad")


def test_写しにその日からの行が無ければ_写しをそのまま写して_足す行を並べる(tmp_path: Path):
    stored = stored_facts(tmp_path)
    extra = pd.DataFrame({"race_id": ["c"], "race_date": ["2026-12-29"], "horse_no": [7], "win_odds": [None]})
    folder = kochi_day.gather(stored, extra, "2026-12-29", tmp_path / "facts-live")
    assert (folder / kochi_day.STORED).read_bytes() == stored.read_bytes()
    assert sorted(pd.read_parquet(folder)["race_id"]) == ["a", "b", "c"]


def day_frame(finished: bool) -> pd.DataFrame:
    """同じ日・同じ競馬場の3レース（4頭ずつ）。a01_features.load が返す表のうち、当日の傾向が使う列。``finished`` が偽なら、3R はまだ走っていない。"""
    rows = []
    for race_no, winner, corner in ((1, 2, 1), (2, 4, 3), (3, 1, 2)):
        for horse_no in range(1, 5):
            run = finished or race_no < 3
            rows.append({"race_id": f"r{race_no}", "race_date": "2026-12-29", "venue_code": "54", "race_no": race_no, "horse_no": horse_no, "ran": True, "field": 4,
                         "finish": (1.0 if horse_no == winner else 2.0) if run else np.nan, "corner4": (float(corner) if horse_no == winner else 4.0) if run else np.nan})
    return pd.DataFrame(rows)


def today_values(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {"early_share_mean3": np.full(len(frame), 0.3), "post_share": (frame["horse_no"] / frame["field"]).to_numpy(dtype=float)}
    a01_features.day_bias(frame, out)
    return {name: values[(frame["race_id"] == "r3").to_numpy()] for name, values in out.items() if name.startswith("today_")}


def test_まだ走っていないレースの当日の傾向は_走り終えた表から作った値と同じになる(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(a01_features, "load", lambda facts=None: day_frame(finished=False))
    assert np.isnan(today_values(a01_features.load())["today_races_before"]).all()          # そのままでは、当日の傾向が付かない
    with kochi_materials.with_today_trend("r3"):
        waiting = a01_features.load()
    assert (waiting.loc[waiting["race_id"] == "r3", "finish"] == 1).sum() == 1
    found, wanted = today_values(waiting), today_values(day_frame(finished=True))
    assert set(found) == set(wanted) and found["today_races_before"].tolist() == [2.0] * 4
    for name in wanted:
        np.testing.assert_allclose(found[name], wanted[name], rtol=1e-12, err_msg=name)
    assert np.isnan(today_values(a01_features.load())["today_races_before"]).all()          # 抜けたら元に戻る


def test_過去走の材料は_そのレースの馬だけに絞って読み_終わったら元に戻す(tmp_path: Path):
    facts, sql = common.FACTS, past_runs._SQL
    with kochi_materials.only_horses_of(tmp_path / "day.parquet", RACE):
        assert common.FACTS == tmp_path / "day.parquet" and f"where race_id = '{RACE}'" in past_runs._SQL and "venue_code = '54'" not in past_runs._SQL
    assert common.FACTS == facts and past_runs._SQL == sql


def test_能力の予想のモデルは_その年のものが無ければ_手元のいちばん新しい年(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    for year, names in ((2025, ("lgb_win", "lgb_top3", "lgb_rank")), (2026, ("lgb_win", "lgb_top3", "lgb_rank")), (2027, ("lgb_win",))):          # 2027 年は学びかけ
        for name in names:
            path = kochi_materials.model_file(year, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
    assert kochi_materials.model_year(2026) == 2026 and kochi_materials.model_year(2027) == 2026 and kochi_materials.model_year(2025) == 2025
    with pytest.raises(FileNotFoundError):
        kochi_materials.model_year(2024)


def test_発売の有無がまだ無いレースは_前の高知ファイナルと同じとみなす(monkeypatch: pytest.MonkeyPatch):
    sold = pd.DataFrame({"race_id": ["f1", "f1", "f2", "f2", "x9"], "ticket": ["単勝", "枠単", "単勝", "枠単", "単勝"], "sold": [1, 1, 1, 0, 1], "votes": [10, 10, 10, 0, 10]})
    book = money.Book(pd.DataFrame({"race_id": ["f1"]}), pd.DataFrame(), sold)
    monkeypatch.setattr(live_kochi.odds, "races", lambda target, period: pd.DataFrame({"race_id": ["f1", "f2", "f3"]}))
    table = live_kochi.sold_like_before(book, "f3")
    mine = table[table["race_id"] == "f3"]
    assert dict(zip(mine["ticket"], mine["sold"])) == {"単勝": 1, "枠単": 0}          # いちばん近い前のファイナル（f2）。ファイナルでないレース（x9）は見ない
    assert len(table) == len(sold) + 2
    with pytest.raises(LookupError):
        live_kochi.sold_like_before(book, "f0")


def test_帳簿は判断の間に1回だけ読み_終わったら元の読み方に戻す(monkeypatch: pytest.MonkeyPatch):
    sold = pd.DataFrame({"race_id": ["f2", "f3"], "ticket": ["単勝", "単勝"], "sold": [1, 1], "votes": [1, 1]})
    calls = []
    monkeypatch.setattr(money.Book, "read", classmethod(lambda cls: calls.append(1) or money.Book(pd.DataFrame(), pd.DataFrame(), sold)))
    with live_kochi.book_with_sold("f3"):
        assert money.Book.read() is money.Book.read() and len(calls) == 1
    assert live_kochi.NOTES["発売の有無"] == "元DB のオッズの見出し"
    money.Book.read()
    assert len(calls) == 2


def test_止められた判断の残した事実表のフォルダは_古いものだけ消す(tmp_path: Path):
    old, new, other = tmp_path / "2026-12-28" / "facts-a-1", tmp_path / "2026-12-29" / "facts-b-2", tmp_path / "2026-12-29" / "models"
    for folder in (old, new, other):
        folder.mkdir(parents=True)
        (folder / "x.parquet").write_bytes(b"x")
    live_kochi.sweep(tmp_path, old.stat().st_mtime + 7200, keep_seconds=3600)          # どれも 2 時間前のもの
    assert not old.exists() and not new.exists() and other.exists()          # 事実表のフォルダだけを消す
    new.mkdir()
    live_kochi.sweep(tmp_path, new.stat().st_mtime + 60, keep_seconds=3600)
    assert new.exists()          # 動いている最中かもしれない新しいものは残す
    live_kochi.remove_if_empty(new)
    live_kochi.remove_if_empty(other)
    assert not new.exists() and other.exists()


def test_売れ方の指数の無い年は_最後の年の値を使う(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(live_kochi.last, "powers_of", lambda minutes: {2025: {"単勝": 1}, 2026: {"単勝": 2}})
    assert live_kochi.powers_of(14, 2026) == {2025: {"単勝": 1}, 2026: {"単勝": 2}}
    assert live_kochi.powers_of(14, 2028)[2027] == {"単勝": 2} and live_kochi.powers_of(14, 2028)[2028] == {"単勝": 2}


def test_代替になった理由は_発表が無いか古いかで分ける():
    race = LiveRace(RACE, "2026-12-29", "高知ファイナル", 1250, None)
    assert live_kochi.reason_of(race, fallback=False) == ""
    assert "届いていない" in live_kochi.reason_of(race, fallback=True)
    late = LiveRace(RACE, "2026-12-29", "高知ファイナル", 1250, Arrival(RACE, 1250, 1200, b"", ()))
    assert "発走 50 分前の発表" in live_kochi.reason_of(late, fallback=True)


class FakeProcess:
    """別のプロセスの代わり。``seconds`` 秒かかる。待つ上限がそれより短ければ、時間切れになる。"""

    def __init__(self, seconds: float) -> None:
        self.seconds, self.killed = seconds, False

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None and timeout < self.seconds and not self.killed:
            raise live_kochi.subprocess.TimeoutExpired("aimed", timeout)
        return 0

    def poll(self) -> int | None:
        return 0 if self.killed or self.seconds == 0 else None

    def kill(self) -> None:
        self.killed = True


def kochi_material() -> Material:
    horses = pd.DataFrame({"horse_no": [1, 2, 3], "rank": [1.0, 2.0, 3.0], "odds": [2.0, 4.0, 9.0], "p_win": [0.5, 0.3, 0.2], "p_top2": [0.7, 0.6, 0.4], "p_top3": [0.9, 0.8, 0.7]})
    return Material(decision.Decision(RACE, "高知ファイナル", {1: "◎"}, [("単勝", 1, 0, 0, 100)], decision.NORMAL, "B", ["根拠"]), horses, frozenset({"単勝"}))


def test_狙い馬の値は_別のプロセスの出力から読み_作れなかった理由は記録に残す(tmp_path: Path):
    out = tmp_path / "aimed.json"
    out.write_text('{"馬": [{"horse_no": 1, "ev_close": 1.25}, {"horse_no": 2, "ev_close": null}], "記録": {"秒": 20.0}}', encoding="utf-8")
    live_kochi.NOTES.clear()
    assert live_kochi.aimed_values((FakeProcess(0), out), 60.0)[1] == 1.25 and np.isnan(live_kochi.aimed_values((FakeProcess(0), out), 60.0)[2])
    assert live_kochi.NOTES[live_kochi.AIMED_NOTE] == {"秒": 20.0}
    assert live_kochi.aimed_values((FakeProcess(90), out), 30.0) == {} and live_kochi.NOTES[live_kochi.AIMED_NOTE] == "間に合わなかった"
    out.write_text('{"失敗": "オッズの発表が届いていない"}', encoding="utf-8")
    assert live_kochi.aimed_values((FakeProcess(0), out), 60.0) == {} and live_kochi.NOTES[live_kochi.AIMED_NOTE] == "オッズの発表が届いていない"
    assert live_kochi.aimed_values((FakeProcess(0), tmp_path / "無い.json"), 60.0) == {} and "読めなかった" in live_kochi.NOTES[live_kochi.AIMED_NOTE]
    assert live_kochi.aimed_values(None, 60.0) == {} and "作らなかった" in live_kochi.NOTES[live_kochi.AIMED_NOTE]


def test_狙い馬の値は_馬の表に列として足す_値が無ければ足さない():
    material = kochi_material()
    found = live_kochi.with_aimed(material, {1: 1.25, 2: float("nan")})
    assert found.horses[close_value.COLUMN].tolist()[0] == 1.25 and found.horses[close_value.COLUMN].iloc[1:].isna().all()          # 値の無い馬（3番）は空
    assert found.decision is material.decision and close_value.COLUMN not in material.horses          # 買い目と、もとの表は変えない
    assert live_kochi.with_aimed(material, {}) is material


def test_別のプロセスは_終わっていなければ止めて_書いたファイルを消す(tmp_path: Path):
    out = tmp_path / "aimed-1.json"
    out.write_text("{}", encoding="utf-8")
    (tmp_path / "aimed-1.json.123.part").write_text("{", encoding="utf-8")
    (tmp_path / "aimed-2.json").write_text("{}", encoding="utf-8")
    process = FakeProcess(90)
    live_kochi.stop_aimed((process, out))
    assert process.killed and sorted(path.name for path in tmp_path.iterdir()) == ["aimed-2.json"]          # ほかの判断のファイルは消さない
    live_kochi.stop_aimed(None)


def test_判断は_代替のときと_発表の無いときは_狙い馬の値を使わない(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    out = tmp_path / "aimed.json"
    out.write_text('{"馬": [{"horse_no": 1, "ev_close": 1.25}], "記録": {}}', encoding="utf-8")
    process, race = FakeProcess(0), LiveRace(RACE, "2026-12-29", "高知ファイナル", 1250, None)
    monkeypatch.setattr(live_kochi, "start_aimed", lambda race: (process, out))
    monkeypatch.setattr(live_kochi, "decided", lambda race: (kochi_material(), False))
    assert live_kochi.decide(race).horses[close_value.COLUMN].iloc[0] == 1.25 and not out.exists()          # 読んだら消す
    out.write_text('{"馬": [{"horse_no": 1, "ev_close": 1.25}], "記録": {}}', encoding="utf-8")
    monkeypatch.setattr(live_kochi, "decided", lambda race: (kochi_material(), True))
    assert close_value.COLUMN not in live_kochi.decide(race).horses and "代替" in live_kochi.NOTES[live_kochi.AIMED_NOTE]
    monkeypatch.setattr(live_kochi, "start_aimed", lambda race: None)
    monkeypatch.setattr(live_kochi, "decided", lambda race: (kochi_material(), False))
    assert close_value.COLUMN not in live_kochi.decide(race).horses
    assert live_kochi.start_aimed is not None and live_kochi.buy_minutes() == live_kochi.live_places.BUY_MINUTES


def test_前の時刻は_買う時刻に合わせてずらす():
    assert aimed_kochi.offsets(14) == {"m_3": 17, "m_20": 20, "m_30": 30, "m_60": 60}          # 14 分前の形なら、確かめの表と同じ
    assert aimed_kochi.offsets(10) == {"m_3": 13, "m_20": 16, "m_30": 26, "m_60": 56}          # 間隔（3・6・16・46 分前）は同じ


def test_発走前の表は_作れない列を空にして_確かめの表と同じ列にする():
    table = pd.DataFrame({"race_id": RACE, "horse_no": [1, 2], "win": [2.0, 4.0], "q_quinella": [0.5, 0.5], "pair_top2": [1.0, 1.0]})
    facts = pd.DataFrame({"race_id": RACE, "horse_no": [2, 1], "a_lgb_win": [0.3, 0.7], "a_lgb_top2": [0.5, 0.9], "a_lgb_top3": [0.6, 0.95]})
    row = {"venue": "54", "race_no": 12, "distance": 1300, "track": "24", "going_dirt": "1", "age_code": "14"}
    found = aimed_kochi.with_race(table, row, "2026-12-29", facts)
    assert found["a_lgb_win"].tolist() == [0.7, 0.3] and found["date"].tolist() == ["2026-12-29"] * 2 and found["distance"].tolist() == [1300, 1300]
    assert found[list(drift_features.NOT_LIVE)].isna().all().all()          # 馬連の列と、本番で作っていない能力の予想


class FakeModel:
    """保存から読み戻せるように、ファイルのいちばん外に置く、モデルの代わり。"""

    def __init__(self, names: list[str]) -> None:
        self.names = names


def test_残したモデルは_形と材料の並びが同じときだけ使い_そうでなければ学び直して残す(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def made(names: list[str]) -> kochi_models.KochiModels:
        return kochi_models.KochiModels(14, [FakeModel(names)], None, [], "table-x.parquet", "2026-12-29 08:40:00")

    monkeypatch.setattr(kochi_models, "FOLDER", tmp_path)
    monkeypatch.setattr(kochi_models, "fit", lambda minutes: made(kochi_models.NAMES))
    first, learned = kochi_models.ready(14)
    assert learned and kochi_models.file_of(14).exists() and first.table == "table-x.parquet"
    again, learned = kochi_models.ready(14)
    assert not learned and again.made == first.made
    kochi_models.file_of(14).write_bytes(pickle.dumps(made(["z_old"])))          # 材料の並びが違う保存は使わない
    assert kochi_models.ready(14)[1]
    kochi_models.file_of(14).write_bytes(b"broken")
    assert kochi_models.ready(14)[1] and not list(tmp_path.glob("*.part"))
