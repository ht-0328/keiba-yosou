"""事実表の写しの読み書き。1つの SQL（かファイル）につき1つのクラス。

| クラス | 読み書きするもの | 返すもの |
|---|---|---|
| ``PastRowsFingerprintRepository`` | 元DB の ``ra``・``se`` | ある日より前の確定成績の行の数と中身の指紋 |
| ``PastFactsRepository`` | 事実表（一時表） | ある日より前の行（Arrow の表） |
| ``CachedFactsTableRepository`` | 写しの行と元DB | 事実表（一時表）を作る |
| ``FactsCacheFile`` | ``<folder>/<元DB>-<日>.parquet`` | 写しの行（見出しが合うときだけ） |
"""

from .cached_facts_table_repository import CachedFactsTableRepository
from .facts_cache_file import FactsCacheFile
from .past_facts_repository import PastFactsRepository
from .past_rows_fingerprint_repository import PastRowsFingerprintRepository

__all__ = ["CachedFactsTableRepository", "FactsCacheFile", "PastFactsRepository", "PastRowsFingerprintRepository"]
