"""テストで使う、通知が書いた直前の買い目のファイルと、払戻の入った地方の元DB（どちらも架空）。"""

from __future__ import annotations

from pathlib import Path

import duckdb

from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import BATTLE, SKIP, LateBets
from 地方の直前の買い目.late_pick import LatePick

#: 12/02 の2レース（A は勝負・B は見送り）と、12/03 の2レース（C は結果あり・D は結果待ち。どちらも勝負）。12/01 の Z は前の決まりで書いたファイル。
Z = "2026120144120101"
A, B, C, D = "2026120244120105", "2026120244120106", "2026120344120107", "2026120344120108"
#: 単勝 6・馬単 6 → 2・3連単 6 → 2 → 1・3・4（3点）・ワイド 6 − 2・馬連 6 − 2・3連複 6 − 2 − 1・3・4（3点）を買う馬。
FULL = LatePick(6, 12.0, 0.65, 1.2, (2, 1, 3, 4), (2,), (2,), (2,))
#: 前の決まりで書いた、単勝だけを買う馬。
SINGLE = LatePick(6, 12.0, 0.5, 1.2, ())
_KEY = ("開催年", "開催月日", "競馬場コード", '"開催回[第N回]"', '"開催日目[N日目]"', "レース番号")
#: 払戻の表の名前と、組を入れる列。
_TABLES = (("hr__単勝払戻", "馬番"), ("hr__馬単払戻", "組番"), ("hr__3連単払戻", "組番"), ("hr__馬連払戻", "組番"), ("hr__ワイド払戻", "組番"),
           ("hr__3連複払戻", "組番"))
#: 払戻の行（表, レース, 馬番か組番, 払戻金）。
_PAYOUTS = (("hr__単勝払戻", A, "06", "000001200"), ("hr__馬単払戻", A, "0602", "000004000"), ("hr__3連単払戻", A, "060201", "000050000"),
            ("hr__馬連払戻", A, "0206", "000001500"), ("hr__ワイド払戻", A, "0206", "000000500"), ("hr__ワイド払戻", A, "0106", "000000300"),
            ("hr__ワイド払戻", A, "0102", "000000200"), ("hr__3連複払戻", A, "010206", "000008000"),
            ("hr__単勝払戻", C, "01", "000000150"), ("hr__馬単払戻", C, "0102", "000000600"), ("hr__3連単払戻", C, "010203", "000003000"),
            ("hr__馬連払戻", C, "0102", "000000400"), ("hr__ワイド払戻", C, "0102", "000000180"), ("hr__3連複払戻", C, "010203", "000000900"))


def local_db(path: Path) -> Path:
    """A は単勝 6（1,200円）・馬単 6→2（4,000円）・3連単 6→2→1（50,000円）・馬連 2−6（1,500円）・ワイド 2−6（500円）・3連複 1−2−6（8,000円）、
    C は 1→2→3 で決まった地方の元DB。D の払戻は無い。"""
    con = duckdb.connect(str(path))
    for table, column in _TABLES:
        con.execute(f'CREATE TABLE "{table}" ({", ".join(f"{name} VARCHAR" for name in (*_KEY, column, "払戻金"))})')
    for table, rid, combo, yen in _PAYOUTS:
        con.execute(f'INSERT INTO "{table}" VALUES (?, ?, ?, ?, ?, ?, ?, ?)', [rid[:4], rid[4:8], rid[8:10], rid[10:12], rid[12:14], rid[14:16], combo, yen])
    con.close()
    return path


def saved_bets(folder: Path) -> Path:
    """通知が書いた直前の買い目のファイル（Z・A・B・C・D）。Z は前の決まりで書いたもの（決まりの名前が無い）で、成績には入らない。"""
    file = LateBetFile()
    file.write(folder / "2026-12-01" / f"{Z}.直前.json", LateBets((SINGLE,), kind=BATTLE, rule=""))
    file.write(folder / "2026-12-02" / f"{A}.直前.json", LateBets((FULL,), kind=BATTLE))
    file.write(folder / "2026-12-02" / f"{B}.直前.json", LateBets((), "買う馬らしさ 0.40（0.55 以上で買う）", kind=SKIP))
    file.write(folder / "2026-12-03" / f"{C}.直前.json", LateBets((FULL,), kind=BATTLE))
    file.write(folder / "2026-12-03" / f"{D}.直前.json", LateBets((FULL,), kind=BATTLE))
    return folder
