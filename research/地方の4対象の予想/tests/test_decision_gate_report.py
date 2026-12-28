"""出してよいかの検査（decision）・最後の評価の門（final_gate）・報告の母数（report）を確かめる。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import base  # noqa: E402
import decision  # noqa: E402
import final_gate  # noqa: E402
import money  # noqa: E402
import report  # noqa: E402

FRAMES = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 7, 9: 8, 10: 8}


def make(bets, marks=None, target=base.GRADED, **other) -> decision.Decision:
    return decision.Decision("r", target, marks or {1: "◎", 2: "○", 7: "△", 3: "消"}, bets, **other)


def test_正しい買い目は通る():
    assert decision.problems(make([("馬単", 1, 2, 0, 100), ("枠連", 1, 7, 0, 100)]), FRAMES, base.TICKETS) == []


@pytest.mark.parametrize(("bet", "word"), [(("馬連", 1, 3, 0, 100), "消の馬"), (("馬連", 1, 4, 0, 100), "印の無い馬"), (("枠連", 1, 8, 0, 100), "印の無い枠"), (("枠連", 1, 1, 0, 100), "無い枠"),
                                         (("3連複", 1, 2, 0, 100), "無い馬番"), (("馬連", 1, 12, 0, 100), "無い馬番"), (("単勝", 1, 0, 0, 150), "金額")])
def test_おかしい買い目は_理由つきで止める(bet, word):
    assert any(word in text for text in decision.problems(make([bet]), FRAMES, base.TICKETS))


def test_必ず出す対象は_見送りも買い目なしも通らない():
    assert decision.problems(make([]), FRAMES, base.TICKETS) == ["買い目が無い"]
    skip = {"kind": decision.SKIP, "reasons": ["割安な馬がいない"]}
    assert decision.problems(make([], **skip), FRAMES, base.TICKETS)
    assert decision.problems(make([], target=base.SOUTH, **skip), FRAMES, base.TICKETS) == []
    assert "発売の無い券種: 枠単" in decision.problems(make([("枠単", 1, 7, 0, 100)]), FRAMES, ("単勝",))


def test_最後の評価は_方式を書いてから1回だけ開く(tmp_path):
    with pytest.raises(PermissionError, match="先に方式"):
        final_gate.open_once(base.SOUTH, "テスト", folder=tmp_path)
    final_gate.plan_file(base.SOUTH, tmp_path).write_text("単勝1点", encoding="utf-8")
    final_gate.open_once(base.SOUTH, "テスト", folder=tmp_path)
    with pytest.raises(PermissionError, match="もう開けて"):
        final_gate.open_once(base.SOUTH, "テスト", folder=tmp_path)
    final_gate.open_once(base.SOUTH, "テスト", again=True, folder=tmp_path)
    final_gate.plan_file(base.SOUTH, tmp_path).write_text("線を直した", encoding="utf-8")
    with pytest.raises(PermissionError):
        final_gate.open_once(base.SOUTH, "テスト", again=True, folder=tmp_path)


def test_報告の母数は_買わないレースも入れ_中止だけを別に数える():
    ids = [f"20250701440101{number:02d}" for number in range(1, 6)]
    races = pd.DataFrame({"race_id": ids, "date": ["2025-07-01"] * 3 + ["2025-08-02"] * 2, "venue": "44", "grade": "", "name": "", "target": base.SOUTH})
    payouts = pd.DataFrame([(race, "単勝", 1, 0, 0, 400) for race in ids[:4]], columns=[*money.KEYS, "payout"])
    book = money.Book(payouts, pd.DataFrame(columns=["race_id", "number", "kind"]), pd.DataFrame([(race, "単勝", 1, 9) for race in ids], columns=["race_id", "ticket", "sold", "votes"]))
    bets = pd.DataFrame([(ids[0], "単勝", 1, 0, 0, 100), (ids[1], "単勝", 2, 0, 0, 100)], columns=[*money.KEYS, "stake"])
    found = report.evaluate("例", races, bets, book, {ids[2]}).values
    assert (found["対象レース"], found["購入レース"], found["見送り"], found["データ不足"], found["結果の欠け"]) == (4, 2, 2, 1, 1)
    assert found["回収率"] == pytest.approx(2.0) and found["レースの的中率"] == pytest.approx(0.5)
    assert "回収率" in report.markdown([report.evaluate("例", races, bets, book)])


def test_格別の表は_格の無い交流重賞を_格なし_にまとめる():
    grades = pd.Series(["A", "C", "D", "S", "", "D"])
    targets = pd.Series([base.GRADED] * 4 + [base.SOUTH, base.SOUTH])
    found = report.grade_names(grades, targets)
    assert found.tolist()[:4] == ["JpnI・GI", "JpnIII", "格なし", "格なし"]
    assert found[4:].isna().all()                # 交流重賞でないレースは、格別の表に出さない


def test_報告の格別の表に_格の無い交流重賞の行が出る():
    ids = ["2025022055050508", "2025070144010111"]
    races = pd.DataFrame({"race_id": ids, "date": ["2025-02-20", "2025-07-01"], "venue": ["55", "44"], "grade": ["D", "A"], "name": ["例の重賞", "例の大賞"], "target": base.GRADED})
    payouts = pd.DataFrame([(race, "単勝", 1, 0, 0, 300) for race in ids], columns=[*money.KEYS, "payout"])
    book = money.Book(payouts, pd.DataFrame(columns=["race_id", "number", "kind"]), pd.DataFrame([(race, "単勝", 1, 9) for race in ids], columns=["race_id", "ticket", "sold", "votes"]))
    bets = pd.DataFrame([(race, "単勝", 1, 0, 0, 100) for race in ids], columns=[*money.KEYS, "stake"])
    table = report.evaluate("例", races, bets, book).slices["格"]
    assert sorted(table.index) == ["JpnI・GI", "格なし"]
