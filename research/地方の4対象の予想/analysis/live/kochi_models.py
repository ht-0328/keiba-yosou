"""高知ファイナルの本番: 決めた方式の予想のモデル（本命の2つと、オッズが無いときの代替）を1回だけ学んで、手元に残す。

決めた方式は、最後の評価の初日（here.FINAL_FROM）より前のレースだけで1回学び、期間の途中で学び直さない（kochi/evaluate_final.py）。
学ぶ行は日が進んでも増えないので、発走前に学び直さず、残したものを使う。並行記録（parallel/decide_kochi.py）と同じ部品で学ぶ:
- 本命: final_fit.fit（移して直す・ファイナルだけ）
- 代替: no_odds.fit（売れ方の見込みと、それを市場の代わりに入れた2つ）
材料の表は、朝の準備（並行記録と同じ段）が作った、いちばん新しい table-<終わりの日>.parquet を読む。
"""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import live_places

KOCHI_FOLDER = live_places.ANALYSIS / "kochi"
if str(KOCHI_FOLDER) not in sys.path:
    sys.path.insert(0, str(KOCHI_FOLDER))

import here  # noqa: E402
import final_fit  # noqa: E402
import linear_model  # noqa: E402
import no_odds  # noqa: E402
import places  # noqa: E402

FOLDER = places.WORK / "live" / here.TARGET
NAMES = linear_model.columns(linear_model.USED)


@dataclass
class KochiModels:
    minutes: int                                   # 使う形（発走の何分前の形か）
    main: list[linear_model.LinearModel]           # 本命（点数は2つの平均）
    crowd: no_odds.Crowd                           # 売れ方の見込み（オッズが無いとき）
    spare: list[linear_model.LinearModel]          # 代替
    table: str                                     # 学んだときに読んだ材料の表の名前
    made: str                                      # 学んだ時刻


def file_of(minutes: int) -> Path:
    return FOLDER / f"models-K{minutes}.pkl"


def latest_table() -> Path:
    """いちばん新しい材料の表（名前の終わりの日が、いちばんあとのもの）。"""
    files = sorted(here.DATA.glob("table-*.parquet"))
    if not files:
        raise FileNotFoundError(f"高知ファイナルの材料の表がありません（朝の準備がまだ）: {here.DATA}")
    return files[-1]


def fit(minutes: int) -> KochiModels:
    """材料の表から学ぶ。学ぶのは here.FINAL_FROM より前のレースだけ。"""
    table = latest_table()
    data = final_fit.Data((minutes,), "最後", table.stem.removeprefix("table-"))
    main = final_fit.fit(data, minutes, here.FINAL_FROM, NAMES)
    crowd, spare = no_odds.fit(data.learn, here.FINAL_FROM)
    return KochiModels(minutes, main, crowd, spare, table.name, f"{datetime.now():%Y-%m-%d %H:%M:%S}")


def save(models: KochiModels) -> Path:
    path = file_of(models.minutes)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")          # 書きかけを読ませない
    part.write_bytes(pickle.dumps(models))
    os.replace(part, path)
    return path


def warm(minutes: int = live_places.MODEL_MINUTES) -> KochiModels:
    """学び直して残す。朝の準備が、材料の表を作り直したあと（parallel/decide_kochi.py の段のあと）に呼べる。呼ばなくても、前に残したものを使う。

    先に、本番の環境変数（live_places.enter）と、作業の写しの門（places.open_copy("高知ファイナル")）が要る。
    """
    models = fit(minutes)
    save(models)
    return models


def ready(minutes: int = live_places.MODEL_MINUTES) -> tuple[KochiModels, bool]:
    """（残してあるモデル, その場で学んだか）。残したものが無いか読めなければ、その場で学んで残す。"""
    path = file_of(minutes)
    if path.exists():
        try:
            found = pickle.loads(path.read_bytes())
            if isinstance(found, KochiModels) and found.minutes == minutes and found.main[0].names == NAMES:
                return found, False
        except Exception:  # noqa: BLE001 — 壊れた保存は捨てて、学び直す
            pass
    return warm(minutes), True


if __name__ == "__main__":
    raise SystemExit("prepare.py か decide.py から使います（環境変数 LOCAL4_LIVE と LOCAL4_PARALLEL が要る）")
