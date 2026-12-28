"""今の方式（実際の通知の買い目）を、決めた方式と同じレースについて、別の方式の名前で記録する形にする（current_live.py）。"""

from __future__ import annotations

import places
import base
import common
import current_live
import odds
import record_files


def main() -> None:
    places.must_be_parallel()
    common.lower_priority()
    record_files.clear(only=current_live.NAME)
    for target in base.TARGETS:
        places.open_copy(target)
        races = odds.races(target, "最後")
        days = {race: day for race, day in zip(races["race_id"], races["date"]) if day >= places.START}
        record_files.save(current_live.NAME, target, current_live.MINUTES, *current_live.decisions(target, days))


if __name__ == "__main__":
    main()
