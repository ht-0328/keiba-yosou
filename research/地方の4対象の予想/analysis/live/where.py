"""本番の計算の置き場を、JSON で答える（朝の準備と成績の段が、研究の部品を読み込まずに置き場を知るために使う）。環境変数 LOCAL4_LIVE と LOCAL4_PARALLEL を付けて流す。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_places  # noqa: E402

if __name__ == "__main__":
    live_places.must_be_live()
    import base
    import places

    print(json.dumps({"作業": str(places.WORK), "data": str(base.DATA), "元DB": str(base.NV_COPY)}, ensure_ascii=False))
