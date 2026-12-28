"""4対象の成績を、同じ部品で数えて1つにまとめる（■16 の項目。ばんえい・交流重賞・高知ファイナル・大井・川崎・船橋・浦和・南関東合計・4対象合計）。

    python s01_combined.py 選ぶ 14        # 期間と、買う時刻（発走の何分前か）
    python s01_combined.py 最後 14        # 門（final_gate）を開けたあとだけ。門の記録に4対象がそろっていなければ止まる

各対象が決めた方式で作った data/bets-<対象>-<期間>-K<分>.parquet と data/missing-….json・skips-….json を読む。
どのレースも1つの対象にだけ入る（二重に数えない）。南関東で行う交流重賞は交流重賞に入れ、南関東の合計には入れない。
期間は対象ごとに長さが違う（交流重賞・高知は「選ぶ」が長い）。合計は、4対象が全部そろう日からあとで数える。
対象ごとに1レースの額が違う（高知は最大 3,000 円）ので、合計は 決めた金額・1点100円・1レース同額 の3通りで出す。主な答えは「決めた金額」。
出力: 合算-<期間>-K<分>.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base  # noqa: E402
import common  # noqa: E402
import final_gate  # noqa: E402
import money  # noqa: E402
import odds  # noqa: E402
import report  # noqa: E402

RACE_YEN = 1000          # 1レースの額をそろえた合計で使う額
SOUTH_VENUES = {"大井": "44", "川崎": "45", "船橋": "43", "浦和": "42"}
#: 回収率の目標（利用者の指示）。
GOALS = ((2.0, "挑戦（200%）"), (1.5, "理想（150%）"), (1.2, "優秀（120%）"), (1.1, "実用（110%）"), (1.0, "最低（100%）"))


def saved(kind: str, target: str, period: str, minutes: int) -> dict[str, str]:
    path = base.DATA / f"{kind}-{target}-{period}-K{minutes}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def bets_of(target: str, period: str, minutes: int) -> pd.DataFrame:
    return pd.read_parquet(base.DATA / f"bets-{target}-{period}-K{minutes}.parquet")


def goal(rate: float) -> str:
    return next((name for line, name in GOALS if rate > line), "未達（100% 以下）")


def shared_span(period: str) -> tuple[str, str]:
    """4対象が全部そろう期間（いちばん遅い初日から、いちばん早い終わりまで）。"""
    spans = [base.PERIODS[target][period] for target in base.TARGETS]
    return max(first for first, _ in spans), min(end for _, end in spans)


def opened(period: str) -> None:
    """最後の評価の期間は、4対象の門が全部開いた記録があるときだけ読む。"""
    if period != "最後":
        return
    log = final_gate.FOLDER / "開けた記録.csv"
    done = {line.split(",")[1] for line in log.read_text(encoding="utf-8").splitlines()} if log.exists() else set()
    if set(base.TARGETS) - done:
        raise PermissionError(f"まだ門を開けていない対象があります: {sorted(set(base.TARGETS) - done)}")
    final_gate._opened.update(base.TARGETS)


def same_race_yen(bets: pd.DataFrame, yen: int = RACE_YEN) -> pd.DataFrame:
    """1レースの合計を同じ額にそろえる（組どうしの比はそのまま。100 円単位にはならないので、比べるための数え方）。"""
    return bets.assign(stake=bets["stake"] * yen / bets.groupby("race_id")["stake"].transform("sum"))


def results(period: str, minutes: int) -> list[report.Result]:
    book = money.Book.read()
    races = {target: odds.races(target, period) for target in base.TARGETS}
    bets = {target: bets_of(target, period, minutes) for target in base.TARGETS}
    missing = {target: set(saved("missing", target, period, minutes)) for target in base.TARGETS}
    out = [report.evaluate(target, races[target], bets[target], book, missing[target]) for target in (base.BANEI, base.GRADED, base.KOCHI_FINAL)]
    south, held = races[base.SOUTH], bets[base.SOUTH]
    for name, code in SOUTH_VENUES.items():
        part = south[south["venue"] == code]
        out.append(report.evaluate(name, part, held[held["race_id"].isin(set(part["race_id"]))], book, missing[base.SOUTH]))
    out.append(report.evaluate("南関東合計", south, held, book, missing[base.SOUTH]))
    first, end = shared_span(period)
    whole = pd.concat(races.values(), ignore_index=True)
    whole = whole[(whole["date"] >= first) & (whole["date"] < end)]
    if whole["race_id"].duplicated().any():
        raise ValueError("同じレースが2つの対象に入っています")
    every = pd.concat(bets.values(), ignore_index=True)
    every = every[every["race_id"].isin(set(whole["race_id"]))]
    gone = set().union(*missing.values())
    ways = {"決めた金額": every, "1点100円": every.assign(stake=100), f"1レース{RACE_YEN:,}円": same_race_yen(every)}
    out += [report.evaluate(f"4対象合計・{name}（{first}〜）", whole, part, book, gone) for name, part in ways.items()]
    return out


def reasons(period: str, minutes: int) -> list[str]:
    out = []
    for target in base.TARGETS:
        for title, kind in (("予想できなかった理由", "missing"), ("見送りの理由", "skips")):
            found = pd.Series(list(saved(kind, target, period, minutes).values()), dtype=str).str.replace(r"[（(].*", "", regex=True).value_counts()
            out += [f"- {target}・{title}: {reason} {count} レース" for reason, count in found.items()]
    return out


def main() -> None:
    period, minutes = sys.argv[1], int(sys.argv[2])
    opened(period)
    made = results(period, minutes)
    head = common.table(["対象", "回収率", "95%の幅", "上位5件を除く", "購入率", "目標"],
                        [[one.title, common.pct(one.values["回収率"]), f"{common.pct(one.values['95%の幅の下'], 0)}〜{common.pct(one.values['95%の幅の上'], 0)}", common.pct(one.values["払戻の上位5件を除いた回収率"]),
                          common.pct(one.values["購入率"]), goal(one.values["回収率"])] for one in made])
    text = [f"# 4対象の成績（{period}・発走 {minutes} 分前のオッズ）", "", head, "", *reasons(period, minutes), "", report.markdown(made)]
    (base.REPORTS / f"合算-{period}-K{minutes}.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print(head)


if __name__ == "__main__":
    main()
