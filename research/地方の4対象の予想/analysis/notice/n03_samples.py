"""「選ぶ」の期間の全レースで通知の文を作って検査し、見本を書く（投稿はしない。最後の評価の期間は読まない）。

    n03_samples.py kochi|graded|banei|south     … 1回に1対象（対象ごとのフォルダに同じ名前の部品があるので、続けて2つは読み込まない）
    n03_samples.py kochi|graded 代替             … どのレースもオッズが届かなかったとして、代替の買い目の文を作る（買い目は data/notice-spare-<対象>.parquet に残し、n04_records.py が数える）
    n03_samples.py まとめ                       … 対象ごとの検査の結果を 検査.md にまとめる

先に n01_roughness_lines.py（荒れやすさの区切り）と n04_records.py（過去の成績の行）を流しておく。代替の成績の行まで載せるには、代替 → n04 → 代替 の順に流す。
出力: 通知の見本/<対象>.md・通知の見本/検査.md・data/notice-check-<対象>.json
"""

from __future__ import annotations

import importlib
import json
import sys
from collections import Counter
from pathlib import Path

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import common  # noqa: E402
import decision  # noqa: E402
import items  # noqa: E402
import notice_text  # noqa: E402

PERIOD, LIMIT = "選ぶ", 2000                   # LIMIT = Discord の1通の字数の上限
TARGETS = {"graded": base.GRADED, "kochi": base.KOCHI_FINAL, "banei": base.BANEI, "south": base.SOUTH}
OUT = base.REPORTS / "通知の見本"
NO_ODDS = "-オッズなし"
COUNTS = {decision.NORMAL: 4, decision.FALLBACK: 2, decision.SKIP: 3}


def spread(rows: list, count: int) -> list:
    """並びの中から、離れた所を ``count`` 件。"""
    return [rows[at * len(rows) // count] for at in range(min(count, len(rows)))] if len(rows) > count else rows


def check_file(target: str, no_odds: bool = False) -> Path:
    return base.DATA / f"notice-check-{target}{NO_ODDS if no_odds else ''}.json"


def run(short: str, no_odds: bool = False) -> None:
    import n04_records
    from race_facts import RaceFacts

    target = TARGETS[short]
    materials = importlib.import_module(f"sheet_{short}").collect(PERIOD, *([True] if no_odds else []))
    if no_odds:
        decision.bet_table([material.decision for material in materials]).to_parquet(n04_records.spare_file(target), index=False)
    facts = RaceFacts.read(target, PERIOD, base.MAIN_MINUTES)
    made, bad, gaps = [], [], {kind: Counter() for kind in COUNTS}
    for material in materials:
        sheet = facts.sheet(material)
        kind = sheet.decision.kind
        gaps[kind].update(items.empty(sheet))
        try:
            made.append((kind, material.decision.race_id, notice_text.text(sheet)))
        except notice_text.BadSheet as reason:
            bad.append(str(reason))
    sizes = {kind: [len(text) for got, _, text in made if got == kind] for kind in COUNTS}
    kinds = Counter(material.decision.kind for material in materials)
    result = {"対象": target + ("（オッズが届かないとき）" if no_odds else ""), "期間のレース": len(facts.races), "判断したレース": len(materials), "通常": kinds[decision.NORMAL], "代替": kinds[decision.FALLBACK], "見送り": kinds[decision.SKIP], "文にできない": bad,
              "2000字を超える": sum(size > LIMIT for some in sizes.values() for size in some), "字数": {kind: [min(some), sorted(some)[len(some) // 2], max(some)] for kind, some in sizes.items() if some},
              "埋まらない項目": {kind: dict(count) for kind, count in gaps.items() if count}}
    check_file(target, no_odds).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    out = [f"# 通知の見本（{target}）", "", "過去のレースの、発走 14 分前に見えていた材料で作った文。投稿はしていない。" + ("オッズが届かなかったものとして、代わりの買い目を出したもの。" if no_odds else ""), ""]
    for kind, count in COUNTS.items():
        for _, race, text in spread([row for row in made if row[0] == kind], count):
            out += [f"## {kind}（{race}・{len(text)}字）", "", "```", text, "```", ""]
    (OUT / f"{target}{NO_ODDS if no_odds else ''}.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def summary() -> None:
    files = [check_file(target, no_odds) for target in base.TARGETS for no_odds in (False, True)]
    results = [json.loads(path.read_text(encoding="utf-8")) for path in files if path.exists()]
    rows = [[one["対象"], one["期間のレース"], one["判断したレース"], one["通常"], one["代替"], one["見送り"], len(one["文にできない"]), one["2000字を超える"], max(size[2] for size in one["字数"].values())] for one in results]
    out = ["# 通知の文の検査（「選ぶ」の期間の全レース・発走14分前）", "", common.table(["対象", "期間のレース", "判断したレース", "通常", "代替", "見送り", "文にできない", f"{LIMIT:,}字を超える", "いちばん長い文"], rows), "",
           "期間のレースと判断したレースの差は、中止と、元データに結果や発売の情報が無いレース。", "", "## 埋まらない項目（レースの数）", ""]
    for one in results:
        out += [f"### {one['対象']}", "", *[f"- {kind}: " + "・".join(f"{name} {count}" for name, count in gaps.items()) for kind, gaps in one["埋まらない項目"].items()], ""]
        out += [f"- 文にできない: {reason}" for reason in one["文にできない"]]
    out += [f"「{'・'.join(items.MAY_BE_NONE)}」は、当てはまる馬や買い目が無いレースがある項目。そのときは文に「なし」「見送り」と出る。"]
    (OUT / "検査.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    summary() if sys.argv[1] == "まとめ" else run(sys.argv[1], "代替" in sys.argv[2:])
