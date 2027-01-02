"""入口: 研究がとっておいた表（cache）に、値を固定した日より後の行が入っていないかを調べる。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/research_data_audit.py   # 固定した日より後の行があれば終了コード 1

研究の最後の日（2026-12-13）より後・固定した日（2027-01-02）までの行のあるファイルも並べる（「固定前の未使用」の期間に研究が触れた記録）。

封をした期間（値を固定したあとのレース）の値は、仮想運用の置き場所（``reports/帯狙い/2027検証/仮想運用/``）にだけ置き、研究の cache には置かない。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/研究用データの日付の点検.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY, RESEARCH_LAST_DAY  # noqa: E402

#: 日付の列として見る名前。
DATE_COLUMNS = ("date", "race_date", "開催日", "day")
_NPZ_DATES = ("dates", "date")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    table = audit(CACHE)
    late, sealed = table[table["研究の最後の日より後"]], table[table["固定した日より後"]]
    text = ["# 研究用データの日付の点検", "", f"研究に使ってよい最後の日: {RESEARCH_LAST_DAY}・値を固定した日: {FIX_DAY}。調べた場所: `{CACHE.relative_to(OUT.parents[1])}`", "",
            f"調べたファイル {len(table)}・日付の列のあるファイル {int(table['いちばん新しい日'].notna().sum())}・"
            f"**固定した日より後の行のあるファイル {len(sealed)}**・研究の最後の日より後（固定した日まで）の行のあるファイル {len(late) - len(sealed)}", "",
            late.to_markdown(index=False) if len(late) else "研究の最後の日より後の行のあるファイルは無い。", "", "## 全部のファイル", "", table.to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "研究用データの日付の点検.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text[:7]))
    raise SystemExit(1 if len(sealed) else 0)


def audit(folder: Path) -> pd.DataFrame:
    """``folder`` の下の表（parquet・npz）ごとに、いちばん新しい日と、研究の最後の日・固定した日より後の行があるか。"""
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.suffix not in (".parquet", ".npz"):
            continue
        newest = newest_day(path)
        rows.append({"ファイル": path.relative_to(folder).as_posix(), "いちばん新しい日": None if newest is None else str(newest),
                     "研究の最後の日より後": newest is not None and newest > pd.Timestamp(RESEARCH_LAST_DAY),
                     "固定した日より後": newest is not None and newest > pd.Timestamp(FIX_DAY)})
    return pd.DataFrame(rows, columns=["ファイル", "いちばん新しい日", "研究の最後の日より後", "固定した日より後"])


def newest_day(path: Path) -> pd.Timestamp | None:
    """表のいちばん新しい日（日付の列が無ければ None）。"""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            names = [name for name in _NPZ_DATES if name in data.files]
            return pd.Timestamp(data[names[0]].max()) if names and len(data[names[0]]) else None
    names = [name for name in pq.read_schema(path).names if name in DATE_COLUMNS]
    if not names:
        return None
    values = pd.to_datetime(pd.read_parquet(path, columns=[names[0]])[names[0]], errors="coerce").dropna()
    return values.max() if len(values) else None


if __name__ == "__main__":
    main()
