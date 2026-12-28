"""有力候補（決めた方式を、同じ買い目をあとから作り直せる形で残した写し）の置き場と、読む先を写しに切り替える部品。

写しは、プロジェクトと同じ並び（research/・tools/・reports/）の小さな複製で、コード・入る表・途中の表・学んだモデル・答え（保存済みの買い目）が入っている。
``use()`` のあとは、今のコードから流しても、写しの中のコードから流しても、読む表は写しの中のものだけになる。研究の表は読まないし、書き換えない。
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

import runs
import base
import common
import stage2

sys.path.append(str(Path(__file__).resolve().parents[1] / "audit"))
import opened  # noqa: E402

LIST, PLACE = "一覧.csv", "reports/地方の4対象の予想"
#: 写しの根元。写しの中のコードから流したときは、自分のいる所。
ROOT = base.PROJECT if (base.PROJECT / LIST).exists() else base.PROJECT / PLACE / "banei" / "有力候補"
REPORTS = ROOT / PLACE
DATA, MINE = REPORTS / "data", REPORTS / "banei" / "data"
MODELS, CONFIRMED = MINE / "models", MINE / "confirmed.parquet"
CODE_FOLDERS = ("research/地方の4対象の予想/analysis", "research/地方の予想の作り直し/analysis", "tools/ばんえいの予想")

#: 写すもの（種類 → プロジェクトの根元から見た名前）。1段目のモデルと、最後の期間の途中の表は、n30_replay.py が作って残す。
PARTS = {
    "コード": (f"{CODE_FOLDERS[0]}/*.py", f"{CODE_FOLDERS[0]}/banei/*.py", f"{CODE_FOLDERS[0]}/audit/opened.py", *[f"{CODE_FOLDERS[1]}/{name}.py" for name in ("common", "combo", "raw_odds", "settle")],
             f"{CODE_FOLDERS[2]}/banei_runs_repository.py", "pyproject.toml", "uv.lock"),
    "方式の文書": (f"{PLACE}/最後の評価/決めた方式-{base.BANEI}.md", f"{PLACE}/最後の評価/開けた記録.csv"),
    "入る表": tuple(f"{PLACE}/data/{name}.parquet" for name in ("races", "entries", "payouts", "refunds", "sold", "final-枠連", "final-枠単", "raw-0B41", "raw-0B41-最後")),
    "途中の表": tuple(f"{PLACE}/banei/data/{name}" for name in ("features.parquet", "features-最後.parquet", "groups.json", "near.json", "ability-[1-4].parquet", "ability-[1-4]-最後.parquet",
                                                            "main-mix-horses.parquet", "main-mix-K12-horses.parquet", "cand-main-mix.parquet", "cand-main-mix-K12.parquet")),
    "払戻の見込みのモデル": (f"{PLACE}/banei/data/pool-*.txt",),
    "答え": tuple(f"{PLACE}/data/{name}-{base.BANEI}-*" for name in ("bets", "missing", "skips")),
}
#: 写さないコード（並行記録のコードと組で動くので、写しの中では使えない）。
LEFT_OUT = ("n32_later.py",)


def use() -> None:
    """この処理の中だけ、表を読む先を写しにする。最後の評価の期間は、写しに入れた門の記録と方式の文書の指紋が同じときだけ読める。"""
    if base.PARALLEL_END:
        raise SystemExit("環境変数 LOCAL4_PARALLEL（並行記録の計算）を外してから流してください")
    base.DATA, runs.DATA, stage2.NEAR_FILE, runs.confirmed = DATA, MINE, MINE / "near.json", confirmed
    stage2.near_values.cache_clear()
    opened.confirm(base.BANEI, REPORTS / "最後の評価")
    if ROOT == base.PROJECT:
        register_outside()


def register_outside() -> None:
    """写しの中のコードから流したとき、外の見張り（gate.py）の一覧にも番号を足す（写しの中の一覧は、見張りが読まないため）。"""
    listed = ROOT.parents[3] / "reports" / "地方の予想の作り直し" / "logs" / "gate-pids.txt"
    if listed.exists():
        with listed.open("a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()} {common.process_started(os.getpid())}\n")


def confirmed(period: str = "作る＋選ぶ") -> pd.DataFrame:
    """確定した出走の表（元DB の写しから1回だけ取り出して残したもの）のうち、その期間の終わりまで。"""
    table = pd.read_parquet(CONFIRMED)
    return table[table["ymd"] < runs.end_of(period).replace("-", "")].reset_index(drop=True)


def fingerprint(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def kind_of(name: str) -> str:
    """写しの中の置き場 → 種類。"""
    if not name.startswith(PLACE):
        return "コード"
    rest = name.removeprefix(f"{PLACE}/")
    if rest.startswith("最後の評価/"):
        return "方式の文書"
    if rest.startswith("data/"):
        return "答え" if rest.split("/")[1].startswith(("bets-", "missing-", "skips-")) else "入る表"
    return "1段目のモデル" if "/models/" in rest else "払戻の見込みのモデル" if "/pool-" in rest else "途中の表"


def files() -> list[Path]:
    """写しに入っている、一覧に載せるファイルの全部（確かめの記録と、流したときにできる一時のものは除く）。"""
    inside = [path for folder in ("research", "tools", "reports") for path in (ROOT / folder).rglob("*") if path.is_file()]
    return sorted([*[path for path in inside if not {"__pycache__", "logs"} & set(path.parts[len(ROOT.parts):])], *[ROOT / name for name in ("pyproject.toml", "uv.lock")]])


def listing() -> pd.DataFrame:
    rows = [(path.relative_to(ROOT).as_posix(), path.stat().st_size, fingerprint(path)) for path in files()]
    table = pd.DataFrame(rows, columns=["置き場", "バイト", "sha256"])
    return table.assign(種類=table["置き場"].map(kind_of))[["種類", "置き場", "バイト", "sha256"]]
