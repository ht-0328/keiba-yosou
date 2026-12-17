"""学んだ2つのモデルと、同じオッズの馬が来た率の物差しの置き場所（フォルダ）。``fit.py`` が書き、買い目を決めるときに読む。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb

from .late_columns import FEATURES
from .late_models import LateModels
from .market_scale import MarketScale

#: 既定の置き場所（Git 対象外）。
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_FOLDER = PROJECT / "reports" / "地方の直前の買い目" / "models"
_META = "meta.json"
_LIKENESS = "買う馬らしさ"
_PAYBACK = "戻りの見込み"
_SCALE = "同じオッズの馬が来た率.json"
#: 別の種で学んだ組の置き場所（このフォルダの下に、組ごとのフォルダ）。判断がそろうかを比べるためのもので、買い目には使わない。
CHECK_FOLDER = "別の種"
#: 学んだ条件のうち、モデルを見分けるのに使う項目（通知の記録に残す）。
IDENTITY_KEYS: tuple[str, ...] = ("学んだ日", "最後の開催日", "レース数", "種")


class LateModelStore:
    """モデルは ``買う馬らしさ-<番号>.txt``・``戻りの見込み-<番号>.txt``（LightGBM の文字の形式）、学んだ条件は ``meta.json``、
    物差し（``MarketScale``）は ``同じオッズの馬が来た率.json``。無ければ ``FileNotFoundError``、特徴量の数が今の ``FEATURES`` と違えば（特徴量を変えたあと学び直していない）``ValueError``。"""

    def __init__(self, folder: Path = DEFAULT_FOLDER) -> None:
        self._folder = folder

    @property
    def folder(self) -> Path:
        return self._folder

    def save(self, models: LateModels, meta: dict[str, Any]) -> Path:
        self._folder.mkdir(parents=True, exist_ok=True)
        for name, boosters in ((_LIKENESS, models.likeness), (_PAYBACK, models.payback)):
            for old in self._folder.glob(f"{name}-*.txt"):
                old.unlink()
            for index, booster in enumerate(boosters):
                (self._folder / f"{name}-{index}.txt").write_text(booster.model_to_string(), encoding="utf-8")
        (self._folder / _META).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._folder

    def load(self) -> LateModels:
        likeness = self._boosters(_LIKENESS)
        payback = self._boosters(_PAYBACK)
        if not likeness or not payback:
            raise FileNotFoundError(f"直前の買い目のモデルがありません: {self._folder}。先に tools/地方の直前の買い目/fit.py で学んでください")
        counts = {booster.num_feature() for booster in (*likeness, *payback)}
        if counts != {len(FEATURES)}:
            raise ValueError(f"直前の買い目のモデルの特徴量の数（{sorted(counts)}）が今の特徴量（{len(FEATURES)}）と違います。"
                             "tools/地方の直前の買い目/fit.py で学び直してください")
        return LateModels(likeness, payback)

    def save_scale(self, scale: MarketScale) -> Path:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / _SCALE
        path.write_text(json.dumps(scale.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    def load_scale(self) -> MarketScale:
        path = self._folder / _SCALE
        if not path.is_file():
            raise FileNotFoundError(f"同じオッズの馬が来た率の物差しがありません: {path}。先に tools/地方の直前の買い目/fit.py で作ってください")
        return MarketScale.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def check_store(self, name: str) -> LateModelStore:
        """別の種で学んだ組（``name``）の置き場所。"""
        return LateModelStore(self._folder / CHECK_FOLDER / name)

    def load_checks(self) -> list[tuple[str, LateModels]]:
        """別の種で学んだ組（名前の順）。無ければ空。読めない組（特徴量の数が違う・ファイルが欠けた）は入れない
        （比べる組が読めなくても、買い目は出す。記録には読めた組の名前が残る）。"""
        folder = self._folder / CHECK_FOLDER
        loaded = [(path.name, self._loaded(path)) for path in (sorted(folder.iterdir()) if folder.is_dir() else [])]
        return [(name, models) for name, models in loaded if models is not None]

    @staticmethod
    def _loaded(path: Path) -> LateModels | None:
        try:
            return LateModelStore(path).load()
        except (FileNotFoundError, ValueError):
            return None

    def meta(self) -> dict[str, Any]:
        path = self._folder / _META
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def identity(self) -> dict[str, Any]:
        """モデルを見分ける情報（学んだ日・学んだ最後の開催日・レース数・種）。学んだ条件のファイルが無ければ空。"""
        meta = self.meta()
        return {key: meta[key] for key in IDENTITY_KEYS if key in meta}

    def _boosters(self, name: str) -> tuple[lgb.Booster, ...]:
        paths = sorted(self._folder.glob(f"{name}-*.txt"))
        return tuple(lgb.Booster(model_str=path.read_text(encoding="utf-8")) for path in paths)
