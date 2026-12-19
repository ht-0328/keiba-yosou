"""印のルールの買い目（設計書「買うレースと買い目を決める」08 の 2）。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from 共通.codes import VENUE_NAMES
from yosou.shared.betting import BRACKET, TicketType

from 今週の予想.axis_ticket_rule import HORSE_AXIS, TOP_AXIS, AxisTicketRule
from 今週の予想.combo_value_rule import ALL_RACES, HIGH_RACES, HIGH_TOP_COMBOS, TOP_COMBOS, ComboValueRule
from 今週の予想.horse_pool import FAVORITES, LONGSHOTS, MODEL_TOP, NOT_DANGER, STRONG_FAVORITES, UP_TO, HorsePool
from 今週の予想.pool_trio_ticket_rule import PoolTrioTicketRule
from 今週の予想.place_axis_ticket_rule import PlaceAxisTicketRule
from 今週の予想.race_condition import AGREED, FAVORITE_ODDS, FIELD_SIZE, HAS_DANGER, TOP3_SHARE, RaceCondition

#: 1単位の金額（円）。08 の 2 の「1点の額」は単位で書いてあるので、合計を金額で出すときに使う。
UNIT_YEN = 1000
#: 1点の額の最小の単位（円）。回収率は 1点 100円で数える。
POINT_YEN = 100
#: ☆ を買い目の相手に入れる複勝の期待値の線（07 の 5）。複勝の買い目の線は ``PLACE_BUY_LINE``。
PLACE_VALUE_LINE = 1.25
#: 複勝の買い方（08 の「採用している券種（複勝）」。研究「レースの種類ごとの買い方」の docs/04 の手順6）: ◎の期待値 1.00 以上で ``PLACE_MIN_FIELD`` 頭以上の
#: レースで、複勝の期待値が ``PLACE_BUY_LINE`` 以上・複勝の最低オッズが ``PLACE_ODDS_CAP`` 倍以下の馬を、期待値の高い順に ``PLACE_MAX_POINTS`` 点まで。
PLACE_BUY_LINE = 1.1
PLACE_ODDS_CAP = 5.0
PLACE_MIN_FIELD = 16
PLACE_MAX_POINTS = 3
PLACE_STAKE_UNITS = 1.0
#: 単勝（期待値）の買い方（研究「レースの種類ごとの買い方」の docs/04 の手順6）: 1番人気の単勝オッズが ``WIN_FAVORITE_MIN`` 倍以上のレースで、
#: 単勝の期待値が ``WIN_VALUE_LINE`` 以上・単勝オッズが ``WIN_ODDS_CAP`` 倍以下の馬を、期待値の高い順に1点。◎ でなくてもよい。
WIN_VALUE_LABEL = f"{TicketType.WIN.label}（期待値）"
WIN_VALUE_LINE = 1.0
WIN_ODDS_CAP = 5.0
WIN_FAVORITE_MIN = 2.3
#: 3連複・3連単の、軸から流す買い目の期待値の線（固定。検証期間では決めない。08 の 2）。
COMBO_VALUE_LINE = 1.0
#: 合計の行の組。元の買い目だけ（軸から流す3連複・3連単を足す前）と、それに軸から流す形を足した2パターン（◎軸・軸馬）。
#: 元の3連複・3連単（◎−○▲☆−○▲△☆ と ◎→○▲☆→○▲△☆）は必ず買う買い目なので、どの合計にも入る（利用者の決定）。
ORIGINAL = "元の買い目だけ"
TOTAL_GROUPS: tuple[str, ...] = (ORIGINAL, TOP_AXIS, HORSE_AXIS)
#: 複勝の買い方の名前（複勝は印ではなく期待値で選ぶので、``MarkTickets`` が別に作る）。2モデル一致の行は、複勝の買い目のうち
#: LightGBM と CatBoost のそれぞれの確率で出した期待値も線以上の馬だけ（比べるための行。合計には入らない）。
PLACE_LABEL = TicketType.PLACE.label
PLACE_AGREE_LABEL = f"{PLACE_LABEL}（2モデル一致）"
#: 6番人気以下の複勝（研究「危険な人気馬を見極める」）: ``LONGSHOT_PLACE_MIN_POPULARITY`` 番人気以下の馬のうち、3着以内の確率が
#: 複勝オッズから見た3着以内率より ``LONGSHOT_PLACE_EDGE`` 以上高い馬を全部、1点ずつ。どのレースでも買う。印では選ばないので ``MarkTickets`` が別に作る。
#: 線は、研究の7つの区切りの検証期間と、まだ見ていなかった 2021年前半〜2022年前半の両方で回収率 100% を超えた値。
LONGSHOT_PLACE_LABEL = f"{PLACE_LABEL}（6番人気以下・複勝オッズより来る）"
LONGSHOT_PLACE_MIN_POPULARITY = 6
LONGSHOT_PLACE_EDGE = 0.05
#: 平地の重賞のクラス（障害の重賞は、障害を予想しないので最初から入らない）。
GRADED_CLASSES: tuple[str, ...] = ("G1", "G2", "G3")


def is_graded(header: dict | None) -> bool:
    """中央の平地重賞だけ。場名・コースがない旧版はクラスで判定する。"""
    if not header or header.get("クラス") not in GRADED_CLASSES:
        return False
    venue = header.get("競馬場")
    return (not venue or venue in VENUE_NAMES.values()) and not str(header.get("コース", "")).startswith("障害")


@dataclass(frozen=True)
class TicketRule:
    """印の位置で組む券種のルール。``positions`` は組の1頭目・2頭目・3頭目に置く印（券種の馬の数だけ）。

    ``△`` は3頭全部を指す。``label`` は表に出す買い方の名前（設計書 08 の 2 に無い券種は、そう分かるように書く）。
    ``totals`` は、この買い方を入れる合計の組（``TOTAL_GROUPS``）。
    """

    ticket_type: TicketType
    positions: tuple[tuple[str, ...], ...]
    stake_units: float
    label: str
    totals: tuple[str, ...] = TOTAL_GROUPS

    @property
    def value_line(self) -> float | None:
        """期待値では絞らない。"""
        return None

    def combos(self, by_mark: dict[str, list[int]], axes: dict[str, int]) -> list[tuple[int, ...]]:
        """印の組み合わせを全部作り、同じ馬が2回入る組と、順不同の券種で並びだけが違う組は1点にまとめる。
        印の付いた馬がいない位置（☆ の無いレースのワイドなど）は、その印を飛ばす。"""
        choices = [[horse for mark in position for horse in by_mark.get(mark, [])] for position in self.positions]
        if any(not choice for choice in choices):
            return []
        ordered = self.ticket_type.spec.is_ordered
        combos = {tuple(combo) if ordered else tuple(sorted(combo)) for combo in product(*choices) if len(set(combo)) == len(combo)}
        return sorted(combos)


#: 印で組む買い方のルール（08 の 2 の表の順）。馬単は ◎ を1着に固定した形（◎→○▲☆）。
#: 元の3連複・3連単（印の位置で組む）は必ず買う買い目で、どの合計にも入る。軸から流す3連複・3連単（軸の2パターン × 期待値で絞る・絞らない）は、
#: その軸のパターンの合計にだけ入る（期待値で絞らない3連単・絞った3連複は、比べるための行で、どの合計にも入らない）。
#: 期待値で絞る行には、2モデル一致（LightGBM と CatBoost のそれぞれの確率で出した組の期待値も線以上）で絞った行も添える
#: （研究「回収率100超の施策」の施策2。比べるための行で、どの合計にも入らない）。
#: 複勝は印ではなく期待値で選ぶので、``MarkTickets`` が別に作る。
BET_RULES: tuple[TicketRule | AxisTicketRule, ...] = (
    TicketRule(TicketType.WIN, (("◎",),), 1.0, "単勝"),
    TicketRule(TicketType.WIDE, (("◎",), ("☆", "注")), 1.0, "ワイド"),
    TicketRule(TicketType.QUINELLA, (("◎",), ("○", "▲", "☆")), 0.5, "馬連"),
    TicketRule(TicketType.EXACTA, (("◎",), ("○", "▲", "☆")), 0.5, "馬単"),
    TicketRule(TicketType.TRIO, (("◎",), ("○", "▲", "☆"), ("○", "▲", "△", "☆")), 0.3, "3連複（◎−○▲☆−○▲△☆）"),
    TicketRule(TicketType.TRIFECTA, (("◎",), ("○", "▲", "☆"), ("○", "▲", "△", "☆")), 0.1, "3連単（◎→○▲☆→○▲△☆）"),
    AxisTicketRule(TicketType.TRIO, TOP_AXIS, None, 0.3, (TOP_AXIS,)),
    AxisTicketRule(TicketType.TRIO, TOP_AXIS, COMBO_VALUE_LINE, 0.3, ()),
    AxisTicketRule(TicketType.TRIO, TOP_AXIS, COMBO_VALUE_LINE, 0.3, (), agreement=True),
    AxisTicketRule(TicketType.TRIO, HORSE_AXIS, None, 0.3, (HORSE_AXIS,)),
    AxisTicketRule(TicketType.TRIO, HORSE_AXIS, COMBO_VALUE_LINE, 0.3, ()),
    AxisTicketRule(TicketType.TRIO, HORSE_AXIS, COMBO_VALUE_LINE, 0.3, (), agreement=True),
    AxisTicketRule(TicketType.TRIFECTA, TOP_AXIS, None, 0.1, ()),
    AxisTicketRule(TicketType.TRIFECTA, TOP_AXIS, COMBO_VALUE_LINE, 0.1, (TOP_AXIS,)),
    AxisTicketRule(TicketType.TRIFECTA, TOP_AXIS, COMBO_VALUE_LINE, 0.1, (), agreement=True),
    AxisTicketRule(TicketType.TRIFECTA, HORSE_AXIS, None, 0.1, ()),
    AxisTicketRule(TicketType.TRIFECTA, HORSE_AXIS, COMBO_VALUE_LINE, 0.1, (HORSE_AXIS,)),
    AxisTicketRule(TicketType.TRIFECTA, HORSE_AXIS, COMBO_VALUE_LINE, 0.1, (), agreement=True),
)
#: 複勝の買い目の馬を軸にして ◎○▲ に流すワイド・馬連（研究「複勝以外の回収率100超」の手順4。1点の額はワイド・馬連と同じ）。
#: 複勝の買い目が決まってから組むので、``MarkTickets`` が複勝のあとに作る。
PLACE_AXIS_RULES: tuple[PlaceAxisTicketRule, ...] = (
    PlaceAxisTicketRule(TicketType.WIDE, 1.0),
    PlaceAxisTicketRule(TicketType.QUINELLA, 0.5),
)
#: 馬の集まりから組む3連複（研究「危険な人気馬を見極める」）。3連複の荒れ具合（``TrioUpsetJudge``。超荒れと固いは確率の線で決める）で形を決める
#: （``UPSET_TRIO_RULES``。利用者の考え方「どういう荒れ具合かで買い方を決める」）: 固いは買わない（人気決着は市場の値段が正しく、どの形でも
#: 回収率が 100% に届かない。利用者の決定）、中荒れは 穴−強い人気馬−中穴まで（``MID_LONGSHOT_MAX_POPULARITY`` 番人気まで）、大荒れは
#: 穴−中穴まで−中穴まで（どちらも差 −0.05 以上。中荒れより2頭目を広げる）、超荒れは 穴−強い人気馬−消を除いた全頭。どれも危険な人気馬（消）は
#: 入れない。穴（1頭目）は6番人気以下の複勝の馬。形は、研究の 2023〜2026年とまだ見ていなかった 2021年前半〜2022年前半の両方で、
#: 全体の回収率が 100% を超え的中率が高いものを選んだ（中荒れ・大荒れは相手を中穴まで広げると的中率も回収率も上がり、大荒れにオッズの
#: 下限を付けると回収率も的中率も下がった）。
#: ``POOL_TRIO_RULES`` は、それに比べるための行（固いの予想の上位4頭のボックス・中荒れの 穴−人気馬−人気馬・大荒れの 穴−強−強 と 100倍以上・
#: 超荒れの 穴−穴−強・荒れ具合で分けない 穴−強−強）を足したもの。どれも合計には入らない。6番人気以下の複勝のあとに ``MarkTickets`` が作る。
FAVORITE_MAX_POPULARITY = 5
SOLID_TOP_COUNT = 4
MID_LONGSHOT_MAX_POPULARITY = 9
_AXIS, _FAVORITE, _TOP = HorsePool(LONGSHOTS, LONGSHOT_PLACE_EDGE), HorsePool(FAVORITES), HorsePool(MODEL_TOP, count=SOLID_TOP_COUNT)
_STRONG, _LONGSHOT = HorsePool(STRONG_FAVORITES, -0.05), HorsePool(LONGSHOTS, 0.0)
_UP_TO_MID, _UP_TO_MID_STRONG = HorsePool(UP_TO, count=MID_LONGSHOT_MAX_POPULARITY), HorsePool(UP_TO, -0.05, MID_LONGSHOT_MAX_POPULARITY)
_SOLID, _MID, _BIG, _HUGE = "固い", "中荒れ", "大荒れ", "超荒れ"
#: 大荒れの比べる行で買う組のオッズの下限（倍）。利用者の例の値。
BIG_MIN_ODDS = 100.0
UPSET_TRIO_RULES: tuple[PoolTrioTicketRule, ...] = (
    PoolTrioTicketRule(_AXIS, _STRONG, _UP_TO_MID, 0.3, (_MID,)),
    PoolTrioTicketRule(_AXIS, _UP_TO_MID_STRONG, _UP_TO_MID_STRONG, 0.3, (_BIG,)),
    PoolTrioTicketRule(_AXIS, HorsePool(STRONG_FAVORITES, 0.0), HorsePool(NOT_DANGER), 0.3, (_HUGE,)),
)
UPSET_TRIO_LABELS: tuple[str, ...] = tuple(rule.label for rule in UPSET_TRIO_RULES)
POOL_TRIO_RULES: tuple[PoolTrioTicketRule, ...] = (
    *UPSET_TRIO_RULES,
    PoolTrioTicketRule(_TOP, _TOP, _TOP, 0.3, (_SOLID,)),
    PoolTrioTicketRule(_AXIS, _FAVORITE, _FAVORITE, 0.3, (_MID,)),
    PoolTrioTicketRule(_AXIS, _STRONG, _STRONG, 0.3, (_BIG,)),
    PoolTrioTicketRule(_AXIS, _STRONG, _STRONG, 0.3, (_BIG,), min_odds=BIG_MIN_ODDS),
    PoolTrioTicketRule(_AXIS, _LONGSHOT, _STRONG, 0.3, (_HUGE,)),
    PoolTrioTicketRule(_AXIS, _STRONG, _STRONG, 0.3),
)
#: オッズの下限のある買い方の名前 → 下限（倍）。下限に届かない組は ``TorigamiFilter`` が外す。
MIN_ODDS: dict[str, float] = {rule.label: rule.min_odds for rule in POOL_TRIO_RULES if rule.min_odds is not None}
#: 当日の予想で、◎の期待値 1.00 以上のレースで実際に買う買い方（研究「複勝以外の回収率100超」の手順4 で採用の基準を満たした。08 の 2）。
#: 金額は印の単位ではなく、単勝・馬単用の財布から決める（``Wallet.point_yen``）。◎ の単勝は、単勝（期待値）（``WIN_VALUE_LABEL``）に替えた。
HIGH_RACE_LABELS: tuple[str, ...] = (TicketType.EXACTA.label,)
#: 組の期待値で組を選ぶ買い方。組の期待値は、市場とモデルを重みで合わせた組の確率（``ComboBlend``。重みはモデルの置き場所の ``combo_blend.json``）× オッズ。
#: 採用したものは当日の予想で実際に買う（08 の 2。金額は組の期待値用の財布から ``Wallet.point_yen``）。どれも合計には入らない。
#: 馬連・馬単・3連複・3連単は、研究「レースの種類ごとの買い方」の docs/04（手順6）で、2016年〜前の年だけで選んだ決まりが 2019〜2026年で
#: 回収率 100% 超え（90% の幅の下の端も 100% 超え）で、的中率も前の決まりより高かったもの。馬連・馬単は年ごとに選び直す決まりで、ここには
#: 2016〜2026年の全部で選んだものを置く。重みは4券種とも直前1年で推定し直す（``rolling``）。
#: ワイドは手順6 で基準を満たす買い方が見つからなかったので、docs/03 の絞り方（1番人気が 2.9倍以上）を足した前の決まりのまま。
COMBO_VALUE_RULES: tuple[ComboValueRule, ...] = (
    ComboValueRule(TicketType.QUINELLA, HIGH_TOP_COMBOS, 1.1, 30, adopted=True, max_points=3, rolling=True,
                   race_conditions=(RaceCondition(FAVORITE_ODDS, None, 1.8, "1番人気が 1.9倍未満"),)),
    ComboValueRule(TicketType.EXACTA, ALL_RACES, 1.0, 30, adopted=True, max_points=1, rolling=True,
                   race_conditions=(RaceCondition(AGREED, 1.0, None, "2モデル一致"),
                                    RaceCondition(TOP3_SHARE, 0.67522, None, "市場の勝率の上位3頭の和が 0.6752 以上"))),
    ComboValueRule(TicketType.WIDE, HIGH_RACES, 1.0, 300, adopted=True, max_points=3, rolling=True,
                   race_conditions=(RaceCondition(FAVORITE_ODDS, 2.9, None, "1番人気が 2.9倍以上"),)),
    ComboValueRule(TicketType.TRIO, TOP_COMBOS, 1.2, 1000, adopted=True, max_points=5, rolling=True,
                   race_conditions=(RaceCondition(HAS_DANGER, None, 0.0, "危険な人気馬がいない"),)),
    ComboValueRule(TicketType.TRIFECTA, HIGH_TOP_COMBOS, 1.0, 300, adopted=True, rolling=True,
                   race_conditions=(RaceCondition(FIELD_SIZE, 15, None, "15頭以上"),)),
)
#: 枠連の組の期待値の買い方（研究「レースの種類ごとの買い方」の docs/04 の手順6）: ◎の期待値 1.00 以上で、市場の勝率の上位3頭の和が 0.6231 未満
#: （人気が上位3頭に集まっていない）レースで、枠連の組の期待値が 1.1 以上・300倍以下の枠の組を全部。組の確率は馬連の組を枠の組に足し合わせて作り
#: （``BracketValuePicker``）、重みはモデルの置き場所の ``bracket_blend.json``（直前1年で推定し直す）。
BRACKET_VALUE_RULE = ComboValueRule(BRACKET, HIGH_RACES, 1.1, 300, adopted=True, rolling=True,
                                    race_conditions=(RaceCondition(TOP3_SHARE, None, 0.62312, "市場の勝率の上位3頭の和が 0.6231 未満"),))
#: 重賞の買い目（研究「重賞の買い方」の docs/05・07。利用者の決定「重賞は全部勝負」）: 平地の重賞は全部、組の期待値が ``STAKES_VALUE_LINE`` 以上の
#: 3連複（組の確率 ``STAKES_TRIO_MIN_PROBABILITY`` 以上）を組の期待値の高い順に ``STAKES_TRIO_POINTS`` 点と、3連単（組の確率
#: ``STAKES_TRIFECTA_MIN_PROBABILITY`` 以上）を同じく ``STAKES_TRIFECTA_POINTS`` 点。どちらも ``STAKES_ODDS_CAP`` 倍以下の組だけ。
#: 消 を外してから点数を絞る。3連複だけは、通常の組が残らなかったときに重賞特化予想で1点を選べるよう、線未満の組も候補にする。
#: ここで作るのは候補で、買う組は、軸（重賞特化予想の ◎）とその相手だけの組に絞ってから点数まで選ぶ（``StakesComboPick``）。
#: 重賞だけで買うので ``COMBO_VALUE_RULES`` には入れず、``ForecastTickets`` が重賞のときだけ作る。
STAKES_VALUE_LINE = 1.0
STAKES_ODDS_CAP = 1000.0
STAKES_SCOPE = "平地の重賞"
STAKES_TRIO_LABEL = f"{TicketType.TRIO.label}（重賞）"
STAKES_TRIO_POINTS = 5
STAKES_TRIO_MIN_PROBABILITY = 0.005
STAKES_TRIO_RULE = ComboValueRule(TicketType.TRIO, STAKES_SCOPE, 0.0, STAKES_ODDS_CAP, adopted=True,
                                  rolling=True, min_probability=STAKES_TRIO_MIN_PROBABILITY, name=STAKES_TRIO_LABEL)
STAKES_TRIFECTA_LABEL = f"{TicketType.TRIFECTA.label}（重賞）"
STAKES_TRIFECTA_POINTS = 10
STAKES_TRIFECTA_MIN_PROBABILITY = 0.002
STAKES_TRIFECTA_RULE = ComboValueRule(TicketType.TRIFECTA, STAKES_SCOPE, STAKES_VALUE_LINE, STAKES_ODDS_CAP, adopted=True,
                                      rolling=True, min_probability=STAKES_TRIFECTA_MIN_PROBABILITY, name=STAKES_TRIFECTA_LABEL)
#: 重賞の買い目の決まり（通知に並べる順）と、買い方の名前 → 1レースで買う点数。
STAKES_RULES: tuple[ComboValueRule, ...] = (STAKES_TRIO_RULE, STAKES_TRIFECTA_RULE)
STAKES_POINTS: dict[str, int] = {STAKES_TRIO_LABEL: STAKES_TRIO_POINTS, STAKES_TRIFECTA_LABEL: STAKES_TRIFECTA_POINTS}
#: 実際に買う組の期待値の買い方の全部（枠連を含む。枠連は ``ComboValuePicker`` では作らないので ``COMBO_VALUE_RULES`` とは分ける）。
ALL_COMBO_VALUE_RULES: tuple[ComboValueRule, ...] = (*COMBO_VALUE_RULES, BRACKET_VALUE_RULE)
#: 当日の予想で実際に買う、組の期待値の買い方の名前。
COMBO_VALUE_LABELS: tuple[str, ...] = tuple(rule.label for rule in ALL_COMBO_VALUE_RULES if rule.adopted)
#: 表に並べる買い方の名前の順（複勝と、その2モデル一致の行と、6番人気以下の複勝と、複勝の馬を軸にした行は単勝の次。組の期待値の行は馬単の次。
#: 馬の集まりから組む3連複は最後）。
RULE_LABELS: tuple[str, ...] = (BET_RULES[0].label, WIN_VALUE_LABEL, PLACE_LABEL, PLACE_AGREE_LABEL, LONGSHOT_PLACE_LABEL,
                                *(rule.label for rule in PLACE_AXIS_RULES),
                                *(rule.label for rule in BET_RULES[1:4]), *(rule.label for rule in ALL_COMBO_VALUE_RULES),
                                *(rule.label for rule in BET_RULES[4:]), *(rule.label for rule in POOL_TRIO_RULES))
#: 合計の組 → その合計に入れる買い方の名前（複勝と6番人気以下の複勝はどの合計にも入る）。
TOTAL_MEMBERS: dict[str, tuple[str, ...]] = {
    group: (BET_RULES[0].label, PLACE_LABEL, LONGSHOT_PLACE_LABEL,
            *(rule.label for rule in (*PLACE_AXIS_RULES, *BET_RULES[1:], *POOL_TRIO_RULES) if group in rule.totals))
    for group in TOTAL_GROUPS
}


def combo_text(horses: tuple[int, ...]) -> str:
    """馬番の並びを、払戻・オッズの表の組番（2桁ずつ並べた文字列）にする。例: (1, 5) → ``0105``。"""
    return "".join(f"{int(horse):02d}" for horse in horses)
#: 全レースで出す印の買い目（印で組む買い方 ``BET_RULES`` のうち4つ。設計書 08 の 2「当日の予想の全レースの印の買い目」）。
#: オッズの動きで直した当日の予想で、印どおりに全レースで買ったとき、2025年9月6日からの全レースで回収率 100% を超えた4つ
#: （ワイドと3連複は届かなかった）。1点ごとに期待値を付け、レースごとに見込みの回収率（期待値の平均。1点同じ額で買ったとき）を出す。
#: 馬単の裏（○▲☆→◎）は、裏（1着が ○▲☆ のどれかで ◎ が2着か3着）の当たる確率が線以上のレースだけ足す（``ReverseExactaJudge``。
#: 研究「裏目を買うかの予想」）。
MARK_VALUE_LABELS: tuple[str, ...] = ("単勝", "馬連", "馬単", "馬単（裏）", "3連単（◎→○▲☆→○▲△☆）")
#: 馬単の裏の買い方（1点の額の単位は表の馬単と同じ。印の買い目の金額は、どれが当たっても同じ額が戻るように配り直す）。
REVERSE_EXACTA_RULE = TicketRule(TicketType.EXACTA, (("○", "▲", "☆"), ("◎",)), 0.5, "馬単（裏）", totals=())
#: 印の買い目の組の期待値を出すためのルール（その券種の全部の組の期待値を出すだけで、組は選ばない）。組の期待値は、組の期待値の買い目と同じ
#: 市場とモデルを重みで合わせた組の確率 × オッズ（重みは ``combo_blend.json``）。単勝は ◎ の単勝の期待値。
MARK_VALUE_RULES: tuple[ComboValueRule, ...] = tuple(
    ComboValueRule(ticket_type, ALL_RACES, 0.0, float("inf"), adopted=False, name=f"{ticket_type.label}（印の期待値）")
    for ticket_type in (TicketType.QUINELLA, TicketType.EXACTA, TicketType.TRIFECTA))
#: 高配当の買い目（予想「高配当の組が当たるかを予想」。``HighPayoutPicker``）: 当日の予想で、組のオッズが券種ごとの高配当の線以上・上限未満で、
#: 予想の確率 × オッズ（期待値）が ``HIGH_PAYOUT_VALUE_LINE`` 以上の組を、1レース・1券種につき確率の高い順に ``HIGH_PAYOUT_MAX_POINTS`` 点まで、1点 ``POINT_YEN`` 円ずつ買う。券種ごとの線と上限（帯）は予想のパッケージの
#: ``DEFAULT_BANDS``。財布と買う計画には入れず、点数と金額を出すだけ。ほかの買い方とは別に単独で買うので、トリガミの確かめはしない。
#: 対象の券種・期待値の線・1レース1券種の上限の点数（確率の高い順。None は上限なし）は、ここを変えれば今週の予想・発走前の通知・その日の結果・
#: 道具「高配当の買い目」の成績（``stats.py`` の既定の期待値の線と上限の点数。券種は成績では5券種の全部を出す）に効く。
#: 期待値の線は予想のパッケージの ``DEFAULT_VALUE_LINE`` と同じ値
#: （パッケージを import すると学習の部品まで読み込んで重いので、ここに値を書き、テストで一致を確かめる）。
#: 決めた理由: 学習に使っていない年の予測で 2020〜2026年を数えると、期待値 1.05 以上・10点までなら、ワイド・馬連・馬単・3連複の4券種とも
#: 探す期間・確かめる期間のどちらも回収率が 100% を超え、回収率の幅の下の端も 100% を超えた。3連単はどの決まりでも下の端が 100% に
#: 届かなかったので、本番では出さない（成績は ``tools/高配当の買い目/stats.py`` で引き続き数える）。
HIGH_PAYOUT_TICKET_TYPES: tuple[TicketType, ...] = (TicketType.WIDE, TicketType.QUINELLA, TicketType.EXACTA, TicketType.TRIO)
HIGH_PAYOUT_VALUE_LINE = 1.05
HIGH_PAYOUT_MAX_POINTS: int | None = 10
#: 高配当の買い目の買い方の名前（券種 → 名前。対象から外した券種の、前に保存した予想も読めるように、扱える5券種の全部を持つ）。
HIGH_PAYOUT_LABELS: dict[TicketType, str] = {
    ticket_type: f"{ticket_type.label}（高配当）"
    for ticket_type in (TicketType.WIDE, TicketType.QUINELLA, TicketType.EXACTA, TicketType.TRIO, TicketType.TRIFECTA)}
#: 荒れる型の買い目（通知には出さず、予想の JSON に残して道具「その日の結果」で数える買い方）: 高配当の予想の馬単で、期待値（確率 × オッズ）が
#: ``UPSET_EXACTA_VALUE_LINE`` 以上の組を、確率の高い順に ``UPSET_EXACTA_MAX_POINTS`` 点まで。帯（60倍以上）は高配当の買い目と同じ。
#: 高配当の買い目（期待値 1.05 以上の中から 10点）とは選ぶ順が違うので、別の買い方の名前で予想に残す。
UPSET_EXACTA_LABEL = "馬単（荒れる型）"
UPSET_EXACTA_VALUE_LINE = 1.15
UPSET_EXACTA_MAX_POINTS = 10
#: トリガミの確かめをしない買い方の名前（単独で買う買い方。``TorigamiFilter``）。重賞の買い目は、ここで作るのが候補（買う点数より多い）なので、
#: 候補の数でトリガミを確かめると買う組が変わってしまう。
NO_TORIGAMI_LABELS: frozenset[str] = frozenset({*HIGH_PAYOUT_LABELS.values(), UPSET_EXACTA_LABEL, *STAKES_POINTS})
