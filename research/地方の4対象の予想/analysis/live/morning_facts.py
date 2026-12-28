"""朝の準備の段: 事実表（地方と中央）と、オッズを使わない材料の表を、前の日までのレースで作り直す（並行記録の p05_facts.py と同じ部品）。

並行記録との違いは、読む元だけ。
- 地方: 元DB そのもの（読み取り専用。通知の朝の準備の中で動くので、取り込みとぶつからない）。
- 中央: 並行記録が毎晩作る、中央の元DB の写し（中央の通知や取り込みが元DB を使っている朝に、元DB を開かないため）。
  写しが無ければ、中央の事実表は前に作ったもののままにする（交流重賞の中央の馬の近走が、その分だけ古くなる）。
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_places  # noqa: E402
import places  # noqa: E402
import a01_features  # noqa: E402
import base  # noqa: E402
import common  # noqa: E402
import p05_facts  # noqa: E402

#: 並行記録が写した、中央の元DB。
JV_NIGHTLY = places.ORIGINAL / "並行記録" / "作業" / "前の研究" / "data" / "jvdata-copy.duckdb"


def main() -> None:
    end = live_places.must_be_live()
    shutil.copy2(p05_facts.build(base.NV_COPY, ["--local"], end), common.FACTS)
    print(f"地方の事実表: {common.FACTS.name}", flush=True)
    if JV_NIGHTLY.exists():
        shutil.copy2(p05_facts.build(JV_NIGHTLY, [], end), base.DATA / "facts-jra.parquet")
        print("中央の事実表: facts-jra.parquet", flush=True)
    else:
        print(f"中央の元DB の写しが無いので、中央の事実表は前のままにします（{JV_NIGHTLY}）", flush=True)
    a01_features.main()


if __name__ == "__main__":
    main()
