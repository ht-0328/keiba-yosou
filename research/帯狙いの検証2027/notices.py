"""入口⑧: 通知の記録（発走前に投稿した印と買い目）を、3連単の当たりの組と突き合わせる。元DB は読まない。

    uv run python research/帯狙いの検証2027/notices.py

当たりの組と払戻は、保存してある払戻の表（2026-12-20 まで）と、仮想運用の道具が書いた精算（``tools/帯狙い/virtual.py``。それより後の日）から読む。
どちらにも無いレースは「払戻が分からない」として数だけ出す。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/通知の買い目の突合.md``・``通知の買い目の突合.csv``。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.notice_tickets import NOTICE_CATEGORIES, NoticeTickets  # noqa: E402
from 帯狙いの検証2027.analysis.paths import LATE, NOTICES, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY  # noqa: E402

_TRIFECTA = "3連単"
#: 仮想運用の道具が書いた精算の置き場（2026年の写しと、2027年の仮想運用）。
_SETTLED = (OUT / "仮想運用の写し2026" / "精算", OUT / "仮想運用" / "精算")


def main() -> None:
    winners = _winners()
    rows, unknown = [], 0
    for notice in _notices().values():
        found = winners.get(notice["rid"])
        if found is None:
            unknown += 1
            continue
        rows.append(NoticeTickets().row(notice, *found))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "通知の買い目の突合.csv", index=False, encoding="utf-8-sig")
    text = ["# 通知の買い目の突合（発走前に投稿した印と買い目 × 3連単の当たりの組）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"通知の記録のあるレース: {len(rows) + unknown}。払戻が分からないレース: {unknown}。", "",
            "## 1. 分類（3連単の買い目と印で決める）", "", _counts(table).to_markdown(index=False), "",
            "## 2. 印は1〜3着を拾えていたか", "", _marks(table).to_markdown(index=False), "",
            "## 3. 帯に届きえたレース（3連単 100倍以上）で、3連単の買い目があったレースの一覧", "",
            table[table["帯に届きえた"] & (table["3連単の点数"] > 0)].to_markdown(index=False), ""]
    (OUT / "通知の買い目の突合.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text[:12]))


def _notices() -> dict[str, dict]:
    """rid → 投稿に成功した最後の通知の記録。"""
    latest: dict[str, dict] = {}
    for path in sorted(NOTICES.glob("2*/*.json")):
        if path.parent.name[:10] > FIX_DAY.isoformat():
            continue  # 値を固定した日より後の通知は、封をした期間なので研究で読まない
        notice = json.loads(path.read_text(encoding="utf-8"))
        if notice.get("投稿", {}).get("結果") == "成功":
            latest[notice["rid"]] = notice
    return latest


def _winners() -> dict[str, tuple[str, int]]:
    """rid →（3連単の当たりの組番, 100円あたりの払戻）。同着は払戻のいちばん大きい組。"""
    saved = pd.read_pickle(LATE / "払戻.pkl")
    saved = saved[saved["kind"] == _TRIFECTA].sort_values("pay")
    winners = {str(row.rid): (f"{int(row.combo):06d}", int(row.pay)) for row in saved.itertuples()}
    for folder in _SETTLED:
        for path in sorted(folder.glob("*/*.json")):
            hits = json.loads(path.read_text(encoding="utf-8"))["3連単の当たり"]
            if hits:
                top = max(hits, key=lambda hit: hit["払戻"])
                winners[path.stem] = (top["組"], int(top["払戻"]))
    return winners


def _counts(table: pd.DataFrame) -> pd.DataFrame:
    groups = (("全部のレース", table["rid"].notna()), ("帯に届きえたレース（3連単 100倍以上）", table["帯に届きえた"]), ("百万馬券", table["百万馬券"]))
    rows = []
    for name, inside in groups:
        for kind, part in [("全部の型", table[inside]), *table[inside].groupby("型")]:
            rows.append({"レース": name, "型": kind, "数": len(part), **{category: int((part["分類"] == category).sum()) for category in NOTICE_CATEGORIES}})
    return pd.DataFrame(rows)


def _marks(table: pd.DataFrame) -> pd.DataFrame:
    groups = (("全部のレース", table["rid"].notna()), ("帯に届きえたレース（3連単 100倍以上）", table["帯に届きえた"]), ("百万馬券", table["百万馬券"]))
    return pd.DataFrame([{"レース": name, "数": int(inside.sum()), "上位3頭が全部 印の馬": int(table.loc[inside, "上位3頭が全部 印の馬"].sum()),
                          "割合": round(float(table.loc[inside, "上位3頭が全部 印の馬"].mean()), 3) if inside.any() else None} for name, inside in groups])


if __name__ == "__main__":
    main()
