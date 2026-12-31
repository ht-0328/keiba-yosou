"""その日の成績のうち、狙い馬の買い目（単勝の狙い馬の単勝と複勝。notice/close_value.py）の分。関数だけの部品で、results.py が使う。

狙い馬の買い目は、決めた方式の買い目（判断の記録の「買い目」）とは別の買い目（記録の「単勝の狙い馬」の「買い目」）なので、成績も別に数える。
レースごとの精算は、成績の置き場の ``FOLDER`` の <開催日>.csv に書く（決めた方式の <開催日>.csv とは別のファイル）。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AIMED, BETS = "単勝の狙い馬", "買い目"
FOLDER = "狙い馬の買い目"
TITLE = "狙い馬の買い目"
NOTE = "単勝の狙い馬の単勝と複勝。決めた方式の買い目とは別に数える"
BET_COLUMNS = ["race_id", "ticket", "a", "b", "c", "stake"]
COLUMNS = ["開催日", "race_id", "対象", "券種", "馬番", "購入額", "返還額", "払戻額", "的中"]


def bets_of(records: list[dict]) -> pd.DataFrame:
    """判断の記録から、狙い馬の買い目（精算の部品 money.settle に渡す形）。前の形の記録（「買い目」の無いもの）には無い。"""
    rows = [(record["race_id"], *bet) for record in records for bet in (record.get(AIMED) or {}).get(BETS) or []]
    return pd.DataFrame(rows, columns=BET_COLUMNS)


def table(day: str, records: list[dict], settled: pd.DataFrame) -> pd.DataFrame:
    """1点1行の精算（``COLUMNS``）。``settled`` は money.settle の結果（結果の出たレースの分だけ）。"""
    targets = {record["race_id"]: record["対象"] for record in records}
    rows = [[day, row.race_id, targets[row.race_id], row.ticket, int(row.a), float(row.stake), float(row.refunded_stake), float(row.paid), int(row.paid > 0)] for row in settled.itertuples(index=False)]
    return pd.DataFrame(rows, columns=COLUMNS)


def percent(paid: float, stake: float) -> str:
    return "－" if not stake else f"{paid / stake:.0%}"


def part(name: str, rows: pd.DataFrame) -> str:
    stake, paid = float(rows["購入額"].sum()), float(rows["払戻額"].sum())
    return f"{name} {len(rows)}点 的中 {int(rows['的中'].sum())}・{percent(paid, stake)}"


def line(title: str, rows: pd.DataFrame) -> str:
    """「狙い馬の買い目: 3頭・6点 600円 → 払戻 450円・回収率 75%（単勝 3点 的中 0・0%／複勝 3点 的中 1・150%）」の形。"""
    stake, paid = float(rows["購入額"].sum()), float(rows["払戻額"].sum())
    back = f"・返還 {int(rows['返還額'].sum()):,}円" if rows["返還額"].sum() else ""
    parts = "／".join(part(ticket, rows[rows["券種"] == ticket]) for ticket in dict.fromkeys(rows["券種"]))
    return f"{title}: {rows[['開催日', 'race_id', '馬番']].drop_duplicates().shape[0]}頭・{len(rows)}点 {int(stake):,}円 → 払戻 {int(paid):,}円・回収率 {percent(paid, stake)}（{parts}）{back}"


def saved(folder: Path, day: str, rows: pd.DataFrame) -> pd.DataFrame:
    """その日の精算を書いて、その日までの全部の日の精算を返す。"""
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / f"{day}.csv", index=False, encoding="utf-8-sig")
    every = pd.concat([pd.read_csv(path, dtype={"race_id": str}) for path in sorted(folder.glob("????-??-??.csv"))], ignore_index=True)
    return every[every["開催日"] <= day]


def texts(rows: pd.DataFrame, every: pd.DataFrame) -> list[str]:
    """投稿する文に足す行。狙い馬の買い目が1点も無ければ空。"""
    out = [line(f"{TITLE}（{NOTE}）その日", rows)] if len(rows) else []
    if len(every) and every["開催日"].nunique() > 1:
        out.append(line(f"{TITLE} {every['開催日'].min()} からの通算", every))
    return out


def report(every: pd.DataFrame) -> list[str]:
    """成績.md に足す節。狙い馬の買い目が1点も無ければ空。"""
    if every.empty:
        return []
    lines = [f"## {TITLE}", "", f"{NOTE}。払戻は元DB の確定の値。", ""]
    lines += [f"- {line(day, rows)}" for day, rows in every.groupby("開催日", sort=True)]
    return [*lines, "", line("通算", every), ""]
