"""今週の予想で使う、1レースの表の列の名前。"""

from __future__ import annotations

HORSE_ID = "horse_id"
HORSE_NO = "horse_no"
HORSE_NAME = "horse_name"
#: 3着以内に入る確率（予想。2つのモデルの平均）。
PROBABILITY = "probability"
#: 1着になる確率（1着のモデル。2つのモデルの平均。1着のモデルが無ければ欠損値）。
WIN_PROBABILITY = "win_probability"
#: 見立て（オッズを見ない予想）の、1着になる確率と3着以内に入る確率（2つのモデルの平均）。今回のレースのオッズを使わずに学んだモデルの値で、
#: 印の ○▲△ の順と 消 に使う（設計書「買うレースと買い目を決める」08 の 2）。見立てのモデルが無い予想（前の版）には無い。
OWN_WIN_PROBABILITY = "own_win_probability"
OWN_PROBABILITY = "own_probability"
#: 単勝オッズ（前日・当日だけ。木曜は欠損値）。
WIN_ODDS = "win_odds"
#: 複勝の最低オッズ（前日・当日だけ。複勝の買い目のオッズの上限を見るのに使う）。
PLACE_ODDS_LOW = "place_odds_low"
#: 複勝の最高オッズ（前日・当日だけ。最低オッズと合わせて、複勝オッズから見た3着以内率を出すのに使う）。
PLACE_ODDS_HIGH = "place_odds_high"
#: 単勝の期待値（1着になる確率 × 単勝オッズ。前日・当日だけ。◎ を決めるのに使う）。
WIN_VALUE = "win_value"
#: 単勝人気（単勝オッズの低い順。オッズが無ければ欠損値）。
POPULARITY = "popularity"
#: オッズから見た3着以内率（市場の見立て。前日・当日だけ）。
MARKET_TOP3 = "market_top3"
#: オッズから見た勝率（市場の見立て。前日・当日だけ。組の期待値の「1着の比」に使う）。
MARKET_WIN = "market_win"
#: 複勝の期待値（3着以内の確率 × 見込みの払戻倍率。前日・当日だけ）。
PLACE_VALUE = "place_value"
#: 上げ下げ（logit(予想) − logit(市場の見立て)。市場より来ると見る度合い。前日・当日だけ）。
UPDOWN = "updown"
#: 3着以内に入る確率のレース内順位（1 が最上位）。
RANK = "rank"
#: 印（◎○▲△☆注消と無印 －）と、その印になった理由（1文）。
MARK = "mark"
MARK_REASON = "mark_reason"
#: 軸（◎○▲のうち3着以内の確率がいちばん高い馬なら真。◎ と同じ馬のことも ○ のこともある。設計書「買うレースと買い目を決める」07 の 5）。
#: 3連複・3連単の「軸馬」のパターンで軸にする。
AXIS = "axis"
#: 評価できない馬（所属が招待で、この DB に中央の過去走が無い馬。海外・地方の成績が DB に無いので、モデルの確率はほぼオッズをなぞる）なら真。
#: オッズのある時点は、過去の同じ種類の招待馬の中央での初出走の成績で確率を置き換えて偽に戻す（``UnratedRater``）。
#: 置き換えられなかった馬（木曜など）は真のままで、印（◎○▲△☆注消）を付けず、組の期待値・重賞の買い目・枠連の買い目からも外す（``UnratedHorse``）。
UNRATED = "unrated"
#: 招待馬の確率を置き換えたときの評価の文（``InvitedRate.note``）。置き換えていなければ欠損値。
INVITED_NOTE = "invited_note"
#: ◎ の単勝の期待値の帯（1.00 以上・1.00 未満。期待値の無い木曜は欠損値。設計書「近走と適性から3着以内を予想」の 16 の 6）。
#: レースの全頭に同じ値が入る。買い方の決まりの「◎の期待値 1.00 以上のレース」の判定に使う。レースの的中率・配当率は ``race_grades.py``。
WIN_VALUE_BAND = "win_value_band"
#: 危険な人気馬の判定（人気馬だけ。前日・当日だけ。設計書「買うレースと買い目を決める」07 の 3）。
#: 人気帯・4着以下になる確率（人気馬の予想）・市場から見た4着以下の確率・危険度（その差）・人気帯の線・危険か。
FAVORITE_BAND = "favorite_band"
OUT_PROBABILITY = "out_probability"
MARKET_OUT = "market_out"
DANGER_SCORE = "danger_score"
DANGER_LINE = "danger_line"
IS_DANGER = "is_danger"
#: 3連複の荒れ具合（固い・中荒れ・大荒れ・超荒れ。``TrioUpsetJudge`` が決めたもの。レースに1つ。前日・当日だけ）。
#: 6番人気以下を軸にした3連複で、買うレースを選ぶのに使う（``PoolTrioTicketRule.upset_levels``）。
TRIO_UPSET = "trio_upset"
#: 馬単の裏（○▲☆→◎）まで買うか（``ReverseExactaJudge`` が決めたもの。レースの全頭に同じ値。当日だけ。無ければ買わない）。
REVERSE_EXACTA = "reverse_exacta"
#: 公開ルールの判定（予想の結果の辞書の鍵。``PublicRulePicker.judge``。直した ◎・期待値・相手・勝負か。当日だけ。当日でなければ None）。
PUBLIC_RULE = "public_rule"
#: 高配当の買い目の決まり（予想の結果の辞書の鍵。``HighPayoutPicker.conditions``。期待値の線・券種ごとの高配当の線・学習済みモデルを読めたか。
#: 当日の予想だけ。ほかの時点と、前の版の予想には無い）。
HIGH_PAYOUT = "high_payout"
DANGER_COLUMNS: tuple[str, ...] = (FAVORITE_BAND, OUT_PROBABILITY, MARKET_OUT, DANGER_SCORE, DANGER_LINE, IS_DANGER)
#: 推定脚質（逃げ・先行・差し・追込。そのレースより前の直近3走の脚質の中央。過去走の無い馬は None）。型の買い目の展開の見送り
#: （``TypeSkip``）に使う。通知・まとめ・その日の結果が同じ判定になるように、予想の JSON に残す。
STYLE = "style"
