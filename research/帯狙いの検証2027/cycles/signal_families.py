"""学習用の表の材料（オッズ以外）を、出どころの違う5つの系統に分ける。"""

from __future__ import annotations

#: どの系統にも入れる、レースの条件と馬の基本の列。
_BASE = frozenset({
    "競馬場", "芝ダ", "コース", "距離", "馬場状態", "クラス", "出走頭数", "開催月", "牡馬と牝馬が一緒に走るか", "性別", "馬齢", "所属", "枠番", "馬番", "斤量",
    "馬体重", "馬体重の増減", "ブリンカー", "distance_m", "field_size", "class_order", "age", "sex_order", "carried", "body_weight", "weight_change", "frame_no",
    "interval_days", "condition_order", "surface_order", "month", "馬番の位置", "ハンデ戦", "競馬場コード", "所属_栗東", "ブリンカーあり", "斤量とレースの平均との差",
})
_BASE_PREFIXES = ("carried_", "枠の傾向_")
#: 系統の名前 → その系統に入る列の名前の始まり（上から順に当てはめ、どれにも入らない列は「近走」）。
_PREFIXES = {
    "指数": ("指数_", "相手の強さ", "対戦レーティング", "能力スコア", "持ち時計", "best_time"),
    "調教": ("坂路", "ウッド", "直近の調教のコース", "14日以内の調教の本数"),
    "展開": ("展開の予想", "展開スコア", "逃げそうな馬の数", "先頭率の合計", "ほかの馬の先頭率の合計", "推定脚質"),
    "人血統": ("騎手", "調教師", "父", "母", "馬主", "生産者", "セリ", "乗り替わり", "減量騎手"),
}
#: 系統の名前（表の列の順）。
FAMILIES = ("指数", "近走", "人血統", "調教", "展開")


def family_columns(names: list[str]) -> dict[str, list[str]]:
    """系統の名前 → その系統のモデルに渡す列（基本の列 ＋ その系統だけの列）。``names`` はオッズの列を除いた材料の名前。"""
    base = [name for name in names if _is_base(name)]
    own: dict[str, list[str]] = {family: [] for family in FAMILIES}
    for name in names:
        if not _is_base(name):
            own[_family_of(name)].append(name)
    return {family: base + columns for family, columns in own.items()}


def base_columns(names: list[str]) -> list[str]:
    """どの系統にも入れる基本の列（レースの条件と馬の基本）。"""
    return [name for name in names if _is_base(name)]


def _is_base(name: str) -> bool:
    return name in _BASE or name.startswith(_BASE_PREFIXES)


def _family_of(name: str) -> str:
    for family, prefixes in _PREFIXES.items():
        if name.startswith(prefixes):
            return family
    return "近走"
