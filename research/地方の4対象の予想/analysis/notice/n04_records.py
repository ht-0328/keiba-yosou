"""通知に添える過去の成績を、保存済みの買い目から数え直して data/notice-record.json に書く。

    n04_records.py            … 「選ぶ」の期間
    n04_records.py 最後       … 最後の評価の期間（4対象の門が開いたあとに、親だけが流す）

代替の買い目は、通常と分けて数える（混ぜると、代替の成績が見えなくなる）。「選ぶ」の代替は、レースが少なすぎるので、n03_samples.py <対象> 代替 が残した
「どのレースもオッズが届かなかったとした買い目」で数える（交流重賞と高知ファイナル）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import money  # noqa: E402
import records  # noqa: E402
import report  # noqa: E402


def one(target: str, kind: str, bets: pd.DataFrame, races: pd.DataFrame, book: money.Book, span: str) -> dict[str, float | str]:
    values = report.evaluate(kind, races[races["race_id"].isin(set(bets["race_id"]))], bets, book).values
    return {"kind": kind, "span": span, "minutes": base.MAIN_MINUTES, "races": int(values["購入レース"]), "hit": values["レースの的中率"], "rate": values["回収率"], "without5": values["払戻の上位5件を除いた回収率"]}


SPARE_NOTE = "が、どのレースも届かなかったとして数えた値"


def spare_file(target: str) -> Path:
    return base.DATA / f"notice-spare-{target}.parquet"


def main(period: str = "選ぶ") -> None:
    book, races, out = money.Book.read(), pd.read_parquet(base.DATA / "races.parquet"), {}
    for target in base.TARGETS:
        bets = pd.read_parquet(base.DATA / f"bets-{target}-{period}-K{base.MAIN_MINUTES}.parquet")
        first, end = base.PERIODS[target][period]
        last = str((pd.Timestamp(end) - pd.Timedelta(days=1)).date())
        out[target] = {kind: one(target, kind, part, races, book, f"{first[:7]}〜{last[:7]}") for kind, part in bets.groupby("kind")}
        if period == "選ぶ" and spare_file(target).exists():
            spare = pd.read_parquet(spare_file(target))
            out[target][decision.FALLBACK] = {**one(target, decision.FALLBACK, spare, races, book, f"{first[:7]}〜{last[:7]}"), "note": SPARE_NOTE}
    records.FILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(*[text for target in base.TARGETS for text in records.texts(target).values()], sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
