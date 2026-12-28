"""南関東の最後の評価の期間（2026-04-01〜12-27）に、材料・オッズの断面・払戻・保存したモデルがそろっているかを、件数だけで数える（成績・着順は出さない。門も開けない）。

    .venv/Scripts/python.exe -W ignore "research/地方の4対象の予想/analysis/audit/s05_final_ready.py"

断面の表は decks.make を通すと門で止まるので、断片の鍵と発表の時刻だけを読む。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import south_replay as replay  # noqa: E402
import a05_snapshots  # noqa: E402
import common  # noqa: E402
import decks  # noqa: E402
import pandas as pd  # noqa: E402
import pool_paths  # noqa: E402
import setup  # noqa: E402
import teach  # noqa: E402

FIRST, END = replay.base.PERIODS[setup.TARGET]["最後"]


def ids_of(path: Path, **filters) -> set[str]:
    return set(pd.read_parquet(path, columns=["race_id"], **filters)["race_id"].astype(str))


def seen_minutes(races: pd.DataFrame) -> pd.DataFrame:
    """レースごとの、発走 14・12 分前までに発表された最後の断面の古さ（分）。断面が無ければ空。"""
    table = decks.snapshots(set(races["key"]))
    print("断面の列", list(table.columns), flush=True)
    out = {}
    for offset, snap in a05_snapshots.build(table, a05_snapshots.post_times(), (14, 12)).items():
        out[f"K{offset}"] = snap.groupby("race_key")["age"].min() - offset
    return races.set_index("key").join(pd.DataFrame(out))


def main() -> None:
    common.lower_priority()
    races = decks.south_races(FIRST, END)          # 日付・種別だけの表（門は要らない）
    ids = set(races["race_id"])
    print(f"対象 {len(races):,} レース（{races['date'].min()}〜{races['date'].max()}・{races['date'].nunique()} 日）")
    late = [("year", "==", 2026)]
    named = {"材料の表": ids_of(common.FEATURES, filters=late), **{f"能力 {name}": ids_of(common.DATA / f"ability-{name}.parquet") for name in json.loads((common.DATA / "ability-use.json").read_text(encoding="utf-8"))},
             "出走馬": ids_of(replay.base.DATA / "entries.parquet"), "払戻": ids_of(replay.base.DATA / "payouts.parquet"), "発売の印": ids_of(replay.base.DATA / "sold.parquet"),
             "確定 単勝": ids_of(replay.base.DATA / "final-単勝.parquet"), "確定 枠連": ids_of(replay.base.DATA / "final-枠連.parquet")}
    for offset in (14, 12):
        named[f"枠連の断面 K{offset}"] = ids_of(replay.base.DATA / "raw-0B41-最後.parquet", filters=[("which", "==", f"K{offset}")])
    for name, have in named.items():
        lost = races[~races["race_id"].isin(have)]
        print(f"{name}: 無いレース {len(lost)}" + (f"（{', '.join(f'{day} {count}' for day, count in lost.groupby('date').size().items())}）" if len(lost) else ""), flush=True)
    found = seen_minutes(races)
    for name in ("K14", "K12"):
        old, gone = found[found[name] > replay.base.STALE_MINUTES], found[found[name].isna()]
        print(f"単勝の断面 {name}: 無い {len(gone)}（{gone.groupby('date').size().to_dict()}）・20 分より古い {len(old)}（{old.groupby('date').size().to_dict()}）・ふつうの古さ 中央 {found[name].median():.1f} 分", flush=True)
    features = pd.read_parquet(common.FEATURES, columns=["race_id", "race_date", "f_body_weight", "f_condition_no", "f_jockey_win_rate", "f_fig_mean3", "f_runs_before"], filters=late)
    features = features[features["race_id"].isin(ids)]
    month = features["race_date"].astype(str).str[:7]
    print("材料の空の割合（月ごと）\n", features.drop(columns=["race_id", "race_date"]).isna().groupby(month).mean().round(3).to_string())
    for form in ("all", "south"):
        print(form, "2026 年用のモデル", [(teach.MODELS / f"{form}-2026-s{seed}.txt").exists() for seed in (1, 2, 3)])
    for kind in ("payout", "market"):
        for offset in (14, 12):
            print(kind, offset, "係数の四半期", sorted(json.loads((pool_paths.MODELS / f"{kind}-{setup.TARGET}-K{offset}.json").read_text(encoding="utf-8")))[-2:])
    print("購入率の線", list(json.loads((setup.DATA / "購入率の線.json").read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
