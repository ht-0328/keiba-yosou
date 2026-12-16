"""LateSettlement（払戻を当てる）・LateSummary（期間ごとの回収率）・SavedLateBets（通知が書いたファイルを集める）のテスト。払戻は架空。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import BATTLE, SKIP, LateBets
from 地方の直前の買い目.late_payouts import LatePayouts
from 地方の直前の買い目.late_pick import LatePick
from 地方の直前の買い目.late_settlement import LateSettlement
from 地方の直前の買い目.late_summary import LateSummary
from 地方の直前の買い目 import results
from 地方の直前の買い目.saved_late_bets import SavedLateBets

A, B, C = "2026111844120105", "2026111844120106", "2026122044120107"
PICK = LatePick(6, 12.0, 0.5, 1.2, (1, 2, 3, 4, 5), (2, 7))


def _settlement() -> LateSettlement:
    wins = pd.DataFrame({"race_id": [A, B, C], "horse_no": [6, 1, 6], "payout": [1200, 150, 900]})
    trifectas = pd.DataFrame({"race_id": [A, B, C], "first": [6, 1, 6], "second": [2, 6, 7], "third": [1, 2, 1], "payout": [50000, 3000, 80000]})
    exactas = pd.DataFrame({"race_id": [A, B, C], "first": [6, 1, 6], "second": [2, 6, 1], "payout": [4000, 600, 2500]})
    quinellas = pd.DataFrame({"race_id": [A, B, C], "first": [2, 1, 1], "second": [6, 6, 6], "payout": [1500, 300, 900]})
    wides = pd.DataFrame({"race_id": [A, A, A, B], "first": [2, 1, 1, 1], "second": [6, 6, 2, 6], "payout": [500, 300, 200, 150]})
    trios = pd.DataFrame({"race_id": [A, B, C], "first": [1, 1, 1], "second": [2, 2, 6], "third": [6, 6, 7], "payout": [8000, 700, 9000]})
    return LateSettlement(LatePayouts(wins, exactas, trifectas, quinellas, wides, trios))


def test_単勝と馬単と3連単の払戻を当てる_相手に無い馬が来た組は外れ() -> None:
    settled = _settlement().settle([(A, PICK), (B, PICK), (C, PICK)])
    assert settled["win_back"].tolist() == [1200.0, 0.0, 900.0]
    assert settled["trifecta_back"].tolist() == [50000.0, 0.0, 0.0]      # C は 2着が 7番（相手の外）
    assert settled["trifecta_cost"].tolist() == [2000, 2000, 2000] and settled["win_cost"].tolist() == [100, 100, 100]
    assert settled["exacta_back"].tolist() == [4000.0, 0.0, 0.0]         # C は 2着が 1番（馬単の相手の外）
    assert settled["exacta_cost"].tolist() == [200, 200, 200]
    old = LatePick(6, 12.0, 0.5, 1.2, (1, 2, 3, 4, 5))                   # 馬単を足す前の買い目は、馬単を買っていない
    assert _settlement().settle([(A, old)])[["exacta_cost", "exacta_back"]].iloc[0].tolist() == [0, 0.0]


def test_2着を決めた3連単は_その組だけを数える() -> None:
    hit = LatePick(6, 12.0, 0.65, 1.2, (2, 1, 3, 4), (2,), (2,))         # 6 → 2 → 1・3・4 の 3点。A は 6-2-1 で決まった
    miss = LatePick(6, 12.0, 0.65, 1.2, (1, 2, 3, 4), (1,), (1,))        # 6 → 1 → 2・3・4。2着が 1番でないので外れ
    settled = _settlement().settle([(A, hit), (A, miss)])
    assert settled["trifecta_cost"].tolist() == [300, 300] and settled["trifecta_back"].tolist() == [50000.0, 0.0]
    assert settled["exacta_cost"].tolist() == [100, 100] and settled["exacta_back"].tolist() == [4000.0, 0.0]


def test_ワイドと馬連と3連複は_並びを問わずに当てる() -> None:
    hit = LatePick(6, 12.0, 0.65, 1.2, (2, 1, 3, 4), (2,), (2,), (2,))   # ワイド・馬連 6 − 2、3連複 6 − 2 − 1・3・4。A は 6-2-1 で決まった
    near = LatePick(6, 12.0, 0.65, 1.2, (1, 2, 3, 4), (1,), (1,), (1,))  # ワイド・馬連 6 − 1。A のワイド 1 − 6 は当たり、馬連は外れ
    settled = _settlement().settle([(A, hit), (A, near), (C, hit)])
    assert settled["wide_cost"].tolist() == [100, 100, 100] and settled["wide_back"].tolist() == [500.0, 300.0, 0.0]
    assert settled["quinella_cost"].tolist() == [100, 100, 100] and settled["quinella_back"].tolist() == [1500.0, 0.0, 0.0]
    assert settled["trio_cost"].tolist() == [300, 300, 300] and settled["trio_back"].tolist() == [8000.0, 8000.0, 0.0]   # C は 3頭めが 7番（相手の外）
    assert _settlement().settle([(A, PICK)])[["wide_cost", "quinella_cost", "trio_cost"]].iloc[0].tolist() == [0, 0, 0]   # 前の決まりの買い目は買っていない


def test_結果のまだ無いレースは数えない() -> None:
    settled = _settlement().settle([("2026123144120101", PICK), (A, PICK)])
    assert settled["race_id"].tolist() == [A]


def test_まとめは_全体_年_四半期ごとの回収率() -> None:
    table = LateSummary().table(_settlement().settle([(A, PICK), (B, PICK), (C, PICK)]), "題")
    rows = {(row[0], row[1]): row for row in table.rows}
    assert rows[("全体", "単勝")][2:6] == [3, 3, 2, "66.7%"] and rows[("全体", "単勝")][8] == "700.0%"
    assert rows[("全体", "馬単（1着固定）")][3] == 6 and rows[("全体", "馬単（1着固定）")][8] == "666.7%"
    assert rows[("全体", "3連単（1着固定）")][3] == 60 and rows[("全体", "3連単（1着固定）")][8] == "833.3%"
    assert rows[("全体", "単勝")][9] == "0.0%"                           # 上位5本を除くと何も残らない
    assert ("2026年", "単勝") in rows and ("2026Q4", "単勝") in rows
    assert rows[("全体", "ワイド")][2:6] == [0, 0, 0, "—"]                 # 前の決まりの買い目は、ワイド・馬連・3連複を買っていない
    assert rows[("全体", "合計")][2:6] == [3, 69, 2, "66.7%"] and rows[("全体", "合計")][6:9] == ["6,900", "56,100", "813.0%"]


def test_まとめの合計は_全部の券種を足し_どれか当たれば的中() -> None:
    full = LatePick(6, 12.0, 0.65, 1.2, (2, 1, 3, 4), (2,), (2,), (2,))
    table = LateSummary().table(_settlement().settle([(A, full), (B, full), (C, full)]), "題")
    rows = {(row[0], row[1]): row for row in table.rows}
    assert [row[1] for row in table.rows[:7]] == ["単勝", "馬単（1着固定）", "3連単（1着固定）", "ワイド", "馬連", "3連複（軸1頭）", "合計"]
    assert rows[("全体", "ワイド")][2:6] == [3, 3, 1, "33.3%"] and rows[("全体", "3連複（軸1頭）")][3] == 9
    assert rows[("全体", "合計")][2:6] == [3, 30, 3, "100.0%"]             # A は全部当たり、B は 3連複だけ、C は単勝だけ当たり
    assert rows[("全体", "合計")][6:8] == ["3,000", "66,800"]


def test_まとめの馬単と3連単は_その券種を買った馬だけで数える() -> None:
    single = LatePick(6, 12.0, 0.5, 1.2, ())                             # 単勝だけを買う馬（馬単・3連単の線に届かない）
    table = LateSummary().table(_settlement().settle([(A, PICK), (B, single), (C, single)]), "題")
    rows = {(row[0], row[1]): row for row in table.rows}
    assert rows[("全体", "単勝")][2:6] == [3, 3, 2, "66.7%"]
    assert rows[("全体", "馬単（1着固定）")][2:6] == [1, 2, 1, "100.0%"] and rows[("全体", "馬単（1着固定）")][8] == "2000.0%"
    assert rows[("全体", "3連単（1着固定）")][2:6] == [1, 20, 1, "100.0%"] and rows[("全体", "3連単（1着固定）")][8] == "2500.0%"
    only_singles = LateSummary().table(_settlement().settle([(B, single)]), "題")
    assert {(row[0], row[1]): row for row in only_singles.rows}[("全体", "3連単（1着固定）")][2:6] == [0, 0, 0, "—"]   # 買っていなければ「—」


def test_通知が書いたファイルを_期間で集める_前の決まりで書いたファイルは入れない(tmp_path: Path) -> None:
    file = LateBetFile()
    file.write(tmp_path / "2026-11-18" / f"{A}.直前.json", LateBets((PICK,), "", "11181530", rule=""))     # 決まりの名前が無い（前の決まり）
    file.write(tmp_path / "2026-11-19" / f"{A}.直前.json", LateBets((PICK,), kind=BATTLE, rule=""))        # 型はあるが、前の決まり
    file.write(tmp_path / "2026-12-20" / f"{B}.直前.json", LateBets((), "買う馬らしさ 0.40（0.55 以上で買う）", kind=SKIP))
    file.write(tmp_path / "2026-12-20" / f"{C}.直前.json", LateBets((PICK,), kind=BATTLE))
    file.write(tmp_path / "2026-12-21" / f"{A}.直前.json", LateBets.none("時系列オッズの断面がまだ無い"))
    (tmp_path / "2026-12-20" / f"{C}.json").write_text("{}", encoding="utf-8")   # 予想の JSON は読まない
    saved = SavedLateBets(tmp_path)
    assert [rid for rid, _ in saved.read("2026-11-01", "2026-11-30")] == []
    assert [rid for rid, _ in saved.read("0000-00-00", "9999-99-99")] == [B, C, A]
    assert saved.read("2026-12-01", "2026-12-20")[1][1].picks == (PICK,)
    default = results.build_parser().parse_args([])
    assert [rid for rid, _ in saved.read(default.date_from, default.date_to)] == [B, C, A]   # --from を省くと最初から
