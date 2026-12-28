"""作業フォルダで作り直した買い目が、研究で保存した買い目（最後の評価のときのもの）と同じかを比べる。台帳を信じる前の確かめ。

- 比べるのは、記録の初日より前（2026-04-01〜12-27）の、決めた方式の買い目。券種・番号・金額が1点でも違うレースを数える。成績は数えない。
- 比べるのは、作業フォルダで判断を作り直したレースだけ（ばんえいは、2段目を月ごとに学ぶので、記録の初日の月からだけを作り直す。それより前の月は「作り直していない」に数える）。
- 研究の側に無いレース（対象の区分が広がって、あとから対象になったレース）は、違いとは別に数える。
- 「買い目が違う」レースは、金額だけが違うのか、券種・番号も違うのかを分けて数える。
出力は 並行記録/研究の買い目との照合.md と、作業/照合/違い.json（違ったレースの番号）。違いがあっても止めない（成績の表に、違いの数を出す）。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import places
import base
import common
import record_files

OUT, FOUND = places.OUT / "研究の買い目との照合.md", record_files.PAST / "違い.json"
KEY = ["ticket", "a", "b", "c", "stake"]
HEAD = ["対象", "分前", "研究で買ったレース", "作り直していない", "作り直しで買ったレース", "同じ", "買い目が違う", "研究だけが買った", "作り直しだけが買った", "研究に無かったレース"]
#: HEAD のうち、compare の返す名前の始まる位置と、違いとして数える名前。
FIRST_NAME, DIFFERENT = 5, ("買い目が違う", "研究だけが買った", "作り直しだけが買った")
#: 「買い目が違う」のうち、券種と番号は同じで、金額だけが違うレース（違いの中身を分けて数える名前）。
AMOUNT_ONLY = "金額だけが違う"
SHOWN = 15
#: 表の下に出す、南関東の作り直し方の注記（数字は書かない。直す前の内訳と成績への影響は CAUSE_FILE に置く）。
CAUSE_FILE = "研究の買い目との照合-原因.md"
CAUSE = [
    "## 南関東の作り直し方について",
    "",
    "- 南関東だけ、買う時刻の表（deck）を全部作り直すと、研究の買い目と1割ほど違った（金額だけの違いではなく、券種・番号の違い）。原因は材料（事実表・オッズの元ファイル）の違いではなく、"
    "表にほかの日の行が増えると、同じオッズの馬の人気順の付き方と、レースの中の足し算の最後の桁が変わること（同じ時刻の行の順を保たない並べ替えのため）。その小さな差が、月ごとに学び直す「オッズの動き」のモデルで広がっていた。",
    "- いまは、記録の初日より前のレースは研究で保存した表の行をそのまま使い、初日からのレースは1レースずつ作る（south_deck.py）。表の行が増えても、前の日の買い目は動かない。",
    "- それでも南関東に少しだけ残る違いは、予想の材料（事実表）の、近走の指数の列のごく小さな差による（事実表は、自分の元DB の写しから毎回作り直す）。"
    f"直す前の違いの内訳と、成績への影響の大きさは、同じ置き場の {CAUSE_FILE}。",
]


def normalized(bets: pd.DataFrame) -> pd.DataFrame:
    """比べる形（順番の無い券種は、番号を小さい順にそろえる）。"""
    table = bets[["race_id", *KEY]].astype({name: int for name in KEY[1:]}).copy()
    loose = table["ticket"].isin(base.UNORDERED)
    if loose.any():
        numbers = np.sort(table.loc[loose, ["a", "b", "c"]].to_numpy(), axis=1)
        # 0（使わない欄）が前に来るので、後ろへ回す
        table.loc[loose, ["a", "b", "c"]] = [[*[n for n in row if n], *[n for n in row if not n]] for row in numbers.tolist()]
    return table


def by_race(bets: pd.DataFrame) -> dict[str, frozenset]:
    table = normalized(bets)
    return {race: frozenset(part[KEY].itertuples(index=False, name=None)) for race, part in table.groupby("race_id")}


def compare(research: pd.DataFrame, rebuilt: pd.DataFrame, known: set[str]) -> dict[str, list[str]]:
    """``known`` は、研究のときに対象だったレース。"""
    old, new = by_race(research), by_race(rebuilt)
    inside = {race for race in new if race in known}
    return {"同じ": sorted(race for race in old if new.get(race) == old[race]), "買い目が違う": sorted(race for race in old if race in new and new[race] != old[race]),
            "研究だけが買った": sorted(set(old) - set(new)), "作り直しだけが買った": sorted(inside - set(old)), "研究に無かったレース": sorted(set(new) - inside)}


def amount_only(research: pd.DataFrame, rebuilt: pd.DataFrame, races: list[str]) -> list[str]:
    """``races``（買い目が違うレース）のうち、券種と番号の組は同じで、金額だけが違うレース。"""
    old, new = by_race(research), by_race(rebuilt)
    return [race for race in races if {bet[:-1] for bet in old[race]} == {bet[:-1] for bet in new[race]}]


def known_races(target: str) -> set[str]:
    """研究のときの、その対象のレース（研究の置き場の表を読むだけ）。"""
    races = pd.read_parquet(places.ORIGINAL / "data" / "races.parquet", columns=["race_id", "target"])
    return set(races.loc[races["target"] == target, "race_id"])


def one(target: str, minutes: int) -> tuple[list[object], dict[str, list[str]]] | None:
    research, rebuilt = places.ORIGINAL / "data" / f"bets-{target}-最後-K{minutes}.parquet", record_files.PAST / f"{target}-K{minutes}.parquet"
    judged = record_files.PAST / f"{target}-K{minutes}-判断したレース.json"
    if not (research.exists() and rebuilt.exists() and judged.exists()):
        return None
    old, new, covered = pd.read_parquet(research), pd.read_parquet(rebuilt), set(json.loads(judged.read_text(encoding="utf-8")))
    inside = old[old["race_id"].isin(covered)]
    found = compare(inside, new, known_races(target))
    found[AMOUNT_ONLY] = amount_only(inside, new, found["買い目が違う"])
    return [target, minutes, old["race_id"].nunique(), old["race_id"].nunique() - inside["race_id"].nunique(), new["race_id"].nunique(), *[len(found[name]) for name in HEAD[FIRST_NAME:]]], found


def text(rows: list[list[object]], details: dict[str, dict[str, list[str]]]) -> str:
    out = ["# 研究の買い目との照合", "", "作業フォルダで作り直した、記録の初日より前（最後の評価の期間）の買い目を、研究で保存した買い目と比べた。成績は数えていない。", "",
           common.table(HEAD, rows), ""]
    for title, found in details.items():
        for name in HEAD[FIRST_NAME + 1:]:
            if found[name]:
                days = sorted({race[:8] for race in found[name]})
                out += [f"- {title}・{name}: {len(found[name])} レース（開催日 {days[0]}〜{days[-1]}・{len(days)} 日）{split(found, name)}。例 {'、'.join(found[name][:SHOWN])}"]
    return "\n".join([*out, "", *CAUSE]) + "\n"


def split(found: dict[str, list[str]], name: str) -> str:
    """「買い目が違う」の行に足す、違いの中身（金額だけか、券種・番号もか）。ほかの行には何も足さない。"""
    if name != DIFFERENT[0] or AMOUNT_ONLY not in found:
        return ""
    return f"。うち {AMOUNT_ONLY} {len(found[AMOUNT_ONLY])}・券種や番号も違う {len(found[name]) - len(found[AMOUNT_ONLY])}"


def main() -> None:
    places.must_be_parallel()
    rows, details = [], {}
    for target in base.TARGETS:
        for minutes in places.MINUTES:
            got = one(target, minutes)
            if got is None:
                continue
            rows.append(got[0])
            details[f"{target}・{minutes}分前"] = got[1]
    OUT.write_text(text(rows, details), encoding="utf-8", newline="\n")
    FOUND.write_text(json.dumps({title: {name: races for name, races in found.items() if name != "同じ"} for title, found in details.items()}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    different = sum(len(found[name]) for found in details.values() for name in DIFFERENT)
    print(f"研究の買い目との照合: {len(rows)} 通り・違いのあるレース {different}（{OUT}）", flush=True)


if __name__ == "__main__":
    main()
