"""発表時刻と届いた時刻のずれ、通知にかかる時間、買う時刻の断面の古さと欠けを数える（オッズの値と結果は見ない）。

    uv run python "research/地方の4対象の予想/analysis/audit/a04_timing.py"

- 届いた時刻: 通知の進み具合の記録で、時系列オッズ（0B41）の取り込みが終わった時刻。
- その時に手元にあったいちばん新しい発表分: 直前.json の「オッズの発表月日時分」。
- 後から取り直した元ファイル（0B41）には全部の発表分があるので、「発表から何分たった分なら、もう届いていたか」を分ごとに数えられる。
出力は標準出力と reports/地方の4対象の予想/audit/時刻の表.md。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base  # noqa: E402
import common  # noqa: E402
import notify_log  # noqa: E402
import raw_odds  # noqa: E402

NOTIFY = base.PROJECT / "reports" / "発走前の通知"
CLOSING = 2          # 締め切りは発走の約2分前と見る（ネット投票の一般的な締め切り。競馬場で違う）
RECENT = "2026-12-14"          # 通知の遅れを直した（2026-12-13）あとの日。かかる時間はここからだけ数える
LATE_DAYS = ("2026-12-26", "2026-12-27", "2026-12-28")


def cache_file(race_id: str, spec: str = "0B41") -> Path:
    return raw_odds.CACHE / race_id[:4] / f"{spec}{race_id[:10]}{race_id[14:16]}.rtd"


def announced(race_id: str) -> tuple[list[int], bool]:
    """元ファイルの、発売中の発表時刻（0 時からの分）と、確定の断面まで入っているか。"""
    path = cache_file(race_id)
    if not path.exists():
        return [], False
    found = [(raw_odds.minute(record), chr(record[2])) for record in raw_odds.records(path)]
    return sorted({at for at, kind in found if at is not None and kind == raw_odds.MIDDLE}), any(kind != raw_odds.MIDDLE for _, kind in found)


def visible_table(notices: list[tuple[str, notify_log.Notice]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（発表分ごとの、届いていたか）と（通知ごとの、手元の発表分の古さ）。"""
    seen, ages = [], []
    for day, notice in notices:
        path = NOTIFY / "地方" / day / f"{notice.race_id}.直前.json"
        if not (path.exists() and "series" in notice.extra):
            continue
        text = str(json.loads(path.read_text(encoding="utf-8")).get("オッズの発表月日時分") or "")
        if len(text) != 8 or text[:4] != day[5:7] + day[8:]:
            continue
        have, now = int(text[4:6]) * 60 + int(text[6:]), notice.extra["series"] / 60
        if have > now:          # あとから作り直した記録
            continue
        ages.append((day, now - have, notice.post / 60 - have))
        times, complete = announced(notice.race_id)
        if complete:
            seen += [(day, now - at, have >= at) for at in times if 0 <= now - at <= 15]
    return pd.DataFrame(seen, columns=["day", "age", "seen"]), pd.DataFrame(ages, columns=["day", "age", "before"])


def durations(notices: list[tuple[str, notify_log.Notice]], targets: dict[str, str]) -> pd.DataFrame:
    rows = []
    for day, notice in notices:
        if day >= RECENT and notice.race_id and notice.started is not None and notice.fetched and notice.predicted and notice.posted:
            rows.append({"day": day, "対象": targets.get(notice.race_id, base.OTHER), "始め（発走の何分前）": (notice.post - notice.started) / 60, "取り込み": notice.extra.get("series", notice.fetched) - notice.started,
                         "予想": notice.predicted - notice.extra.get("series", notice.fetched), "投稿": notice.posted - notice.predicted, "合計": notice.posted - notice.started, "投稿（発走の何分前）": (notice.post - notice.posted) / 60})
    return pd.DataFrame(rows)


def main() -> None:
    common.lower_priority()
    notices = notify_log.all_days()
    races = pd.read_parquet(base.DATA / "races.parquet", columns=["race_id", "target"])
    spent = durations(notices, dict(zip(races["race_id"], races["target"])))
    seen, ages = visible_table(notices)
    late = ages["day"].isin(LATE_DAYS)
    out = ["# 発表と届いた時刻のずれ・通知にかかる時間", "", "## 発表から何分たった分が、もう届いていたか（通知の取り込みのとき）", "",
           common.table(["発表からの分", "発表分の数", "届いていた割合"], [[f"{int(low)}〜{int(low) + 1}分", len(part), common.pct(part["seen"].mean())] for low, part in seen.groupby(np.floor(seen["age"])) if low <= 9]), "",
           "## 手元にあったいちばん新しい発表分の古さ（分）", "",
           common.table(["日", "通知", "中央", "90%点", "最大", "発走の何分前の発表か（中央）"], [[name, len(part), f"{part['age'].median():.1f}", f"{part['age'].quantile(.9):.1f}", f"{part['age'].max():.1f}", f"{part['before'].median():.0f}"]
                                                                       for name, part in (("ふだん（〜12-25）", ages[~late]), ("年末（12-26〜28）", ages[late]))]), "",
           f"## 通知にかかった時間（{RECENT} から。秒。中央 / 90%点）", "", common.table(["対象", "通知", "取り込み", "予想", "投稿", "合計", "投稿は発走の何分前（中央 / 遅いほうの10%点）"], [
               [name, len(part), *[f"{part[key].median():.0f} / {part[key].quantile(.9):.0f}" for key in ("取り込み", "予想", "投稿", "合計")], f"{part['投稿（発走の何分前）'].median():.1f} / {part['投稿（発走の何分前）'].quantile(.1):.1f}"]
               for name, part in spent.groupby("対象")]), "", "## 何分前に始めれば、人が買う時間が何分残るか", "",
           f"使えるオッズ = 発表から 4 分たった分（ふだんは 99% 届いている。年末は 8 分）。締め切りは発走の {CLOSING} 分前と見た。残る時間 = 始め − かかる時間の 90%点 − {CLOSING} 分。", "",
           common.table(["対象", "始める時刻", "使えるオッズの発表（ふだん）", "同（年末の混む日）", "投稿", "買うのに残る時間"], [
               [name, f"{start} 分前", f"{start + 4} 分前", f"{start + 8} 分前", f"{start - part['合計'].quantile(.9) / 60:.1f} 分前", f"{start - part['合計'].quantile(.9) / 60 - CLOSING:.1f} 分"]
               for name, part in spent.groupby("対象") if name != base.OTHER for start in (10, 8, 6, 5)]), ""]
    (base.REPORTS / "audit" / "時刻の表.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
