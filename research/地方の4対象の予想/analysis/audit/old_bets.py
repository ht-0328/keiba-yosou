"""版（old_odds.VERSIONS）ごとの買い目を audit/古いオッズ/data に置く・読む・決めた方式の保存済みの買い目と1点ずつ比べる部品。

ファイル: 買い目-<対象>-<期間>-<版>.parquet（1行 = 1点）と、買えない-<対象>-<期間>-<版>.json（race_id → 買い目を作れなかった理由）。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

import base
import old_odds

KEYS = ["race_id", "ticket", "a", "b", "c"]
COLUMNS = [*KEYS, "stake", "kind", "confidence"]
PERIODS = ("作る", "選ぶ", "最後")


def path_of(kind: str, target: str, period: str, version: str) -> Path:
    return old_odds.DATA / f"{kind}-{target}-{period}-{version}.{'json' if kind == '買えない' else 'parquet'}"


def save(target: str, period: str, version: str, bets: pd.DataFrame, missing: Mapping[str, str]) -> None:
    """``bets`` には、その期間の買い目だけを渡す。"""
    bets[COLUMNS].sort_values(KEYS).to_parquet(path_of("買い目", target, period, version), index=False)
    path_of("買えない", target, period, version).write_text(json.dumps(dict(sorted(missing.items())), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


def load(target: str, period: str, version: str) -> tuple[pd.DataFrame, dict[str, str]]:
    return pd.read_parquet(path_of("買い目", target, period, version)), json.loads(path_of("買えない", target, period, version).read_text(encoding="utf-8"))


def decided(target: str, period: str, minutes: int = old_odds.LEARNED) -> pd.DataFrame:
    """決めた方式の、保存済みの買い目（共有の表。読むだけ）。"""
    return pd.read_parquet(base.DATA / f"bets-{target}-{period}-K{minutes}.parquet")


def differences(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """片方にしか無い点と、賭け金・種類（通常か代替か）の違う点。"""
    both = old[[*KEYS, "stake", "kind"]].merge(new[[*KEYS, "stake", "kind"]], on=KEYS, how="outer", suffixes=("_保存", "_今回"))
    same = (both["stake_保存"] == both["stake_今回"]) & (both["kind_保存"] == both["kind_今回"])
    return both[~same].reset_index(drop=True)


def check(target: str, period: str, bets: pd.DataFrame) -> str:
    """K14 の版が、保存済みの買い目と同じかを1行で。"""
    old = decided(target, period)
    wrong = differences(old, bets)
    races = sorted(wrong["race_id"].unique())
    return f"{target}・{period}: 保存済み {len(old):,} 点・今回 {len(bets):,} 点・違う点 {len(wrong):,}" + (f"（{len(races)} レース: {races[:5]}）" if races else "")
