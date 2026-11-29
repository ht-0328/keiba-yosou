"""事実表の写し: 前の日までの事実表を Parquet に置いておき、1レースの予想のたびに事実表を全部作り直さないようにする部品。

発走前の通知は、レースごとに新しいプロセスで予想する（元DB を取り込みと取り合わないように、毎回開いて閉じる）。
そのたびに事実表（全成績の一時表）を全部作ると、地方で 70 秒ほど、中央で 25 秒ほどかかっていた。
写しを使うと、前の日までの行はファイルから読み（1〜2 秒）、その日から後の行だけをその場で作る（2 秒ほど）。

流れ: ``FactsCacheStampReader``（今の元DB の見出し）→ ``repository/FactsCacheFile``（見出しが合う写しを読む）→
``repository/CachedFactsTableRepository``（写し＋その日の行で一時表を作る）。写しが無いか古ければ全部作って ``FactsCacheFile`` に書く。
入口は ``FactsCache.prepare``。
"""

from .facts_cache import FactsCache
from .facts_cache_stamp import FactsCacheStamp

__all__ = ["FactsCache", "FactsCacheStamp"]
