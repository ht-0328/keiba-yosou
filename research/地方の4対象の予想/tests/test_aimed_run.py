"""単勝の狙い馬の値を作る別のプロセス（analysis/live/aimed_value.py）と、それを判断と並べて動かす部品（aimed_run.py）。作り物のデータだけで確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel", ANALYSIS / "live"):
    sys.path.insert(0, str(folder))
sys.path.append(str(ANALYSIS / "single"))          # 後ろに足す（同じ名前の places は、並行記録のものを使う。aimed_value.py と同じ）

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import aimed_run  # noqa: E402
import aimed_value  # noqa: E402
import close_value  # noqa: E402
import decision  # noqa: E402
import drift_features  # noqa: E402
from arrival import Arrival  # noqa: E402
from live_race import LiveRace  # noqa: E402
from material import Material  # noqa: E402

RACE = "2026122954120412"


class FakeProcess:
    """別のプロセスの代わり。``seconds`` 秒かかる。待つ上限がそれより短ければ、時間切れになる。"""

    def __init__(self, seconds: float) -> None:
        self.seconds, self.killed = seconds, False

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None and timeout < self.seconds and not self.killed:
            raise aimed_run.subprocess.TimeoutExpired("aimed", timeout)
        return 0

    def poll(self) -> int | None:
        return 0 if self.killed or self.seconds == 0 else None

    def kill(self) -> None:
        self.killed = True


def material() -> Material:
    horses = pd.DataFrame({"horse_no": [1, 2, 3], "rank": [1.0, 2.0, 3.0], "odds": [2.0, 4.0, 9.0], "p_win": [0.5, 0.3, 0.2], "p_top2": [0.7, 0.6, 0.4], "p_top3": [0.9, 0.8, 0.7]})
    return Material(decision.Decision(RACE, "交流重賞", {1: "◎"}, [("複勝", 1, 0, 0, 100)], decision.NORMAL, "B", ["根拠"]), horses, frozenset({"単勝", "複勝"}))


def test_別のプロセスは_対象と届いていた発表の時刻と買う時刻を渡して始める_発表が無ければ始めない(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    asked = {}
    monkeypatch.setattr(aimed_run.subprocess, "Popen", lambda command, **options: asked.update(command=command, options=options) or "process")
    assert aimed_run.start(LiveRace(RACE, "2026-12-29", "交流重賞", 1250, None), tmp_path) is None and not asked
    process, out = aimed_run.start(LiveRace(RACE, "2026-12-29", "交流重賞", 1250, Arrival(RACE, 1250, 1234, b"", ())), tmp_path / "交流重賞")
    words = asked["command"]
    assert process == "process" and out.parent == tmp_path / "交流重賞" and out.parent.is_dir() and out.name.startswith(f"aimed-{RACE}-")
    assert words[3] == str(aimed_run.SCRIPT) and aimed_run.SCRIPT.exists() and words[4] == RACE
    assert words[5:] == ["--target", "交流重賞", "--at", "1234", "--buy", str(aimed_run.live_places.BUY_MINUTES), "--out", str(out)]          # 差し替えていなければ、買う時刻は 10 分前
    assert asked["options"]["stdin"] == aimed_run.subprocess.DEVNULL


def test_狙い馬の値は_別のプロセスの出力から読み_作れなかった理由は記録に残す(tmp_path: Path):
    out, notes = tmp_path / "aimed.json", {}
    out.write_text('{"馬": [{"horse_no": 1, "ev_close": 1.25}, {"horse_no": 2, "ev_close": null}], "記録": {"秒": 20.0}}', encoding="utf-8")
    found = aimed_run.values((FakeProcess(0), out), 60.0, notes)
    assert found[1] == 1.25 and np.isnan(found[2]) and notes[aimed_run.NOTE] == {"秒": 20.0}
    assert aimed_run.values((FakeProcess(90), out), 30.0, notes) == {} and notes[aimed_run.NOTE] == "間に合わなかった"
    out.write_text('{"失敗": "オッズの発表が届いていない"}', encoding="utf-8")
    assert aimed_run.values((FakeProcess(0), out), 60.0, notes) == {} and notes[aimed_run.NOTE] == "オッズの発表が届いていない"
    assert aimed_run.values((FakeProcess(0), tmp_path / "無い.json"), 60.0, notes) == {} and "読めなかった" in notes[aimed_run.NOTE]
    assert aimed_run.values(None, 60.0, notes) == {} and "作らなかった" in notes[aimed_run.NOTE]


def test_狙い馬の値は_馬の表に列として足す_値が無ければ足さない():
    before = material()
    found = aimed_run.attach(before, {1: 1.25, 2: float("nan")})
    assert found.horses[close_value.COLUMN].tolist()[0] == 1.25 and found.horses[close_value.COLUMN].iloc[1:].isna().all()          # 値の無い馬（3番）は空
    assert found.decision is before.decision and close_value.COLUMN not in before.horses          # 買い目と、もとの表は変えない
    assert aimed_run.attach(before, {}) is before


def test_別のプロセスは_終わっていなければ止めて_書いたファイルを消す(tmp_path: Path):
    out = tmp_path / "aimed-1.json"
    out.write_text("{}", encoding="utf-8")
    (tmp_path / "aimed-1.json.123.part").write_text("{", encoding="utf-8")
    (tmp_path / "aimed-2.json").write_text("{}", encoding="utf-8")
    process = FakeProcess(90)
    aimed_run.stop((process, out))
    assert process.killed and sorted(path.name for path in tmp_path.iterdir()) == ["aimed-2.json"]          # ほかの判断のファイルは消さない
    aimed_run.stop(None)


def test_前の時刻は_買う時刻に合わせてずらす():
    assert aimed_value.offsets(14) == {"m_3": 17, "m_20": 20, "m_30": 30, "m_60": 60}          # 14 分前の形なら、確かめの表と同じ
    assert aimed_value.offsets(10) == {"m_3": 13, "m_20": 16, "m_30": 26, "m_60": 56}          # 間隔（3・6・16・46 分前）は同じ


def test_発走前の表は_作れない列を空にして_確かめの表と同じ列にする():
    table = pd.DataFrame({"race_id": RACE, "horse_no": [1, 2], "win": [2.0, 4.0], "q_quinella": [0.5, 0.5], "pair_top2": [1.0, 1.0]})
    facts = pd.DataFrame({"race_id": RACE, "horse_no": [2, 1], "a_lgb_win": [0.3, 0.7], "a_lgb_top2": [0.5, 0.9], "a_lgb_top3": [0.6, 0.95]})
    row = {"venue": "54", "race_no": 12, "distance": 1300, "track": "24", "going_dirt": "1", "age_code": "14"}
    found = aimed_value.with_race(table, row, "2026-12-29", facts)
    assert found["a_lgb_win"].tolist() == [0.7, 0.3] and found["date"].tolist() == ["2026-12-29"] * 2 and found["distance"].tolist() == [1300, 1300]
    assert found[list(drift_features.NOT_LIVE)].isna().all().all()          # 馬連の列と、本番で作っていない能力の予想


def test_先生のずれは_形ごとに_組の種の平均を平均する_組のモデルが無ければ止める():
    raw = pd.DataFrame({"race_id": RACE, "horse_no": [1, 2], "lm": [-1.0, -2.0], "all-s1": [0.2, 0.0], "all-s2": [0.4, 0.2], "south-s1": [-0.3, 0.5]})
    assert aimed_value.shift_of(raw, "all").tolist() == pytest.approx([0.3, 0.1])                          # 全場で学んだ先生だけ（高知ファイナル）
    assert aimed_value.shift_of(raw, "both").tolist() == pytest.approx([0.0, 0.3])                         # 組ごとの平均の平均（交流重賞。種の数が違っても、組は同じ重み）
    assert set(aimed_value.TEACHERS) == {rule.teacher for rule in close_value.RULES.values()}             # 決まりの持つ形は、どれも作れる
    with pytest.raises(LookupError, match="south"):
        aimed_value.shift_of(raw.drop(columns="south-s1"), "both")
