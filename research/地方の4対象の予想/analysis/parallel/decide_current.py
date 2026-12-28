"""今の方式（これまでの予想の買い目。current_live.py）と、本番の通知（決めた方式で実際に通知した買い目。live_notice.py）を、決めた方式と同じレースについて、別の方式の名前で記録する形にする。

2026-12-29 から、4対象のレースで実際に通知されるのは「本番の通知」。「今の方式（実際の通知）」は、これまでの予想が同じレースに出していたはずの買い目の記録として続ける（名前は台帳の続きのために変えない）。
"""

from __future__ import annotations

import places
import base
import common
import current_live
import live_notice
import odds
import record_files


def main() -> None:
    places.must_be_parallel()
    common.lower_priority()
    record_files.clear(only=current_live.NAME)
    record_files.clear(only=live_notice.NAME)
    for target in base.TARGETS:
        places.open_copy(target)
        races = odds.races(target, "最後")
        days = {race: day for race, day in zip(races["race_id"], races["date"]) if day >= places.START}
        record_files.save(current_live.NAME, target, current_live.MINUTES, *current_live.decisions(target, days))
        record_files.save(live_notice.NAME, target, live_notice.MINUTES, *live_notice.decisions(target, {race: day for race, day in days.items() if day >= live_notice.START}))


if __name__ == "__main__":
    main()
