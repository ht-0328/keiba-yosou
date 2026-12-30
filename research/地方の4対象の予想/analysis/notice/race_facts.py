"""判断（Material）に、競馬場・レース名・発走時刻・枠番・馬名・騎手・荒れやすさ・過去の成績の行を足して RaceSheet にする。どの対象でも同じ。"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

import base
import odds
import records
import roughness
import top_single
from material import Material
from sheet import RaceSheet

from 共通.codes import LOCAL_VENUE_NAMES

LINES = base.DATA / "notice-roughness.json"


def race_title(name: str, subtitle: str, condition: str) -> str:
    """レース名。名前の無い平場は、条件（「C3 七」など）で代える。全角の英数字と、続く空白はそろえる。1文字だけの副題（元データで途中が切れたもの）は載せない。"""
    parts = [" ".join(unicodedata.normalize("NFKC", text or "").split()) for text in (name, subtitle, condition)]
    second = parts[1] if len(parts[1]) > 1 else ""
    return f"{parts[0]} {second}".strip() if parts[0] else parts[2] or second


def clock(minutes: float) -> str:
    """0 時からの分 → 「15:26」。前日の発表は「前日 15:26」。"""
    whole = int(minutes)
    return f"{'前日 ' if whole < 0 else ''}{whole % 1440 // 60}:{whole % 60:02d}"


def rough(horses: pd.DataFrame, lines: tuple[float, float]) -> roughness.Roughness | None:
    """買う時刻の単勝の売れ方から見た荒れやすさ。オッズが無ければ None。"""
    priced = horses[horses["odds"].notna()]
    return roughness.judge(roughness.outsider_chance(priced["rank"], 1 / priced["odds"]), lines) if len(priced) else None


@dataclass(frozen=True)
class RaceFacts:
    races: pd.DataFrame                        # race_id が索引
    entries: dict[str, pd.DataFrame]           # race_id → horse_no・frame・name・jockey
    ages: dict[str, float]                     # race_id → 使った断面が発表されたのは発走の何分前か
    lines: tuple[float, float]
    record: dict[str, str]                     # 通常・代替 → 過去の成績の行
    single: dict[str, str] = field(default_factory=dict)   # ◎ の単勝の過去の成績の行（top_single.key → 文）

    @classmethod
    def read(cls, target: str, period: str, minutes: int) -> RaceFacts:
        entered = odds.entries(target, period).rename(columns={"horse_name": "name"})[["race_id", "horse_no", "frame", "name", "jockey"]]
        heads = odds.live(target, period, minutes)[2]
        return cls(odds.races(target, period).set_index("race_id"), dict(list(entered.drop(columns="race_id").groupby(entered["race_id"]))), dict(zip(heads["race_id"], heads["age"] + minutes)),
                   tuple(json.loads(LINES.read_text(encoding="utf-8"))[target]), records.texts(target), top_single.texts(target))

    def sheet(self, material: Material) -> RaceSheet:
        made = material.decision
        race = self.races.loc[made.race_id]
        horses = material.horses.merge(self.entries[made.race_id], on="horse_no", how="left", validate="one_to_one")
        post = int(race["post_time"][:2]) * 60 + int(race["post_time"][2:])
        age = self.ages.get(made.race_id) if horses["odds"].notna().any() else None
        return RaceSheet(LOCAL_VENUE_NAMES[race["venue"]], int(race["race_no"]), race_title(race["name"], race["subtitle"], race["condition"]), clock(post), made, horses, material.sold,
                         "" if age is None else clock(post - age), rough(horses, self.lines), self.record.get(made.kind, ""), self.single)
