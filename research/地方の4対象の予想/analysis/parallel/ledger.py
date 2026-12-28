"""並行記録の台帳（並行記録/台帳.csv）。1行 = 1点の買い目（見送り・作れないレースは、買い目の無い1行）。

- 足すだけで、書いた行は二度と変えない。同じ方式・買う時刻・レースがもう書いてあれば、足さない。
- あとの計算が、書いてある買い目と違っていたら、台帳は変えずに 食い違い.csv に残す（材料の直し・提供元の訂正などで起きうる。成績は台帳のほうで数える）。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from race_record import RaceRecord

KEY = ["方式", "対象", "分前", "race_id"]
BET = ["券種", "a", "b", "c", "金額"]
COLUMNS = ["記録した時刻", "版", *KEY, "開催日", "種類", "推奨度", *BET, "印", "理由"]
GAPS = ["見つけた時刻", "版", *KEY, "台帳", "今回の計算"]
NUMBERS = {"分前": int, "a": int, "b": int, "c": int, "金額": int}


class Ledger:
    """``folder`` の台帳。``version`` は、計算したコードの版（コミットの番号）。"""

    def __init__(self, folder: Path, version: str, now: datetime) -> None:
        self._path, self._gaps = folder / "台帳.csv", folder / "食い違い.csv"
        self._version, self._now = version, f"{now:%Y-%m-%d %H:%M:%S}"

    def read(self) -> pd.DataFrame:
        if not self._path.exists():
            return pd.DataFrame(columns=COLUMNS).astype(NUMBERS)
        return pd.read_csv(self._path, dtype={name: str for name in COLUMNS if name not in NUMBERS} | NUMBERS, keep_default_na=False, encoding="utf-8-sig")

    def add(self, method: str, target: str, minutes: int, records: list[RaceRecord], first_day: str = "") -> tuple[int, int]:
        """（足したレース, 食い違ったレース）。

        - ``first_day`` より前の開催日のレースは足さない（あとから加わった候補に、さかのぼった記録を作らない）。
        - 同じ方式・買う時刻で、ほかの対象の名前でもう書いてあるレースは足さない（対象の区分があとで変わっても、同じレースを二重に数えない）。
        """
        table = self.read()
        mine = table[(table["方式"] == method) & (table["分前"] == minutes)]
        held = {race: (rows.iloc[0]["対象"], summary(rows.iloc[0]["種類"], rows[BET].itertuples(index=False, name=None))) for race, rows in mine.groupby("race_id")}
        fresh = [one for one in records if one.race_id not in held and one.date >= first_day]
        gaps = [(one, held[one.race_id][1]) for one in records if held.get(one.race_id, ("", ""))[0] == target and held[one.race_id][1] != summary(one.kind, one.bets)]
        head = (method, target, minutes)
        append(self._path, COLUMNS, [row for one in fresh for row in self._rows(head, one)])
        append(self._gaps, GAPS, self._new_gaps([(self._now, self._version, *head, one.race_id, old, summary(one.kind, one.bets)) for one, old in gaps]))
        return len(fresh), len(gaps)

    def gaps(self) -> pd.DataFrame:
        """これまでに残した食い違い。"""
        return pd.read_csv(self._gaps, dtype=str, keep_default_na=False, encoding="utf-8-sig") if self._gaps.exists() else pd.DataFrame(columns=GAPS)

    def _rows(self, head: tuple[str, str, int], one: RaceRecord) -> list[tuple]:
        front = (self._now, self._version, *head, one.race_id, one.date, one.kind, one.confidence)
        return [(*front, *bet, one.mark_text(), " / ".join(one.reasons)) for bet in (one.bets or [("", 0, 0, 0, 0)])]

    def _new_gaps(self, rows: list[tuple]) -> list[tuple]:
        """もう残してある食い違い（同じレース・同じ中身）は、くり返し書かない。"""
        if not self._gaps.exists():
            return rows
        old = pd.read_csv(self._gaps, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        known = set(old[GAPS[2:]].itertuples(index=False, name=None))
        return [row for row in rows if tuple(map(str, row[2:])) not in known]


def summary(kind: str, bets) -> str:
    """比べるための、買い目の1行の形（並び順によらない）。"""
    parts = sorted(f"{ticket} {'-'.join(str(int(number)) for number in (a, b, c) if int(number))} {int(yen)}円" for ticket, a, b, c, yen in bets if ticket)
    return f"{kind}: " + "・".join(parts)


def append(path: Path, columns: list[str], rows: list[tuple]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig" if not path.exists() else "utf-8", lineterminator="\n")
