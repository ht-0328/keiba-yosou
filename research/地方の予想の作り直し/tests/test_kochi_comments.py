"""高知の騎手コメントの読み取り（a49）のテスト。作った文だけを使う。"""

from __future__ import annotations

from 地方の予想の作り直し.analysis import a49_kochi_comments as comments

PAGE = """<p>レース成績表</p><p>1番　 <a href="#">アアア</a> 　甲野騎手 良いスタートだったです。</p>
<p>２番　 イイイ 　乙野騎手 出遅れました。砂を被って嫌がりました。</p><p>10番　 ウウウ 　丙野騎手 </p>
<p>11番　 エエエ 　丁野騎手 2番手から楽に抜け出しました。</p><p>この記事は、聞き取りです。</p>"""


def test_parse_reads_every_horse_even_without_comment():
    found = dict(comments.parse(PAGE))
    assert list(found) == [1, 2, 10, 11]
    assert found[1] == "良いスタートだったです。"
    assert found[10] == ""


def test_parse_does_not_split_at_a_position_in_the_comment():
    # 「2番手」は馬番ではない（後ろに空白が無い）
    assert dict(comments.parse(PAGE))[11] == "2番手から楽に抜け出しました。"


def test_marks_follow_the_words():
    found = comments.marks("出遅れました。砂を被って嫌がりました。")
    assert found["スタートの失敗"] == 1.0
    assert found["砂・揉まれ"] == 1.0
    assert found["強い・余裕"] == 0.0


def test_good_start_is_not_a_failure():
    assert comments.marks("良いスタートだったです。")["スタートの失敗"] == 0.0


def test_strong_opponent_is_not_a_strong_horse():
    found = comments.marks("相手が強かったです。")
    assert found["強い・余裕"] == 0.0
    assert found["相手が強い"] == 1.0


def test_distance_and_going_need_a_complaint():
    assert comments.marks("馬場も距離も良かったです。")["距離が合わない"] == 0.0
    assert comments.marks("馬場も距離も良かったです。")["馬場が合わない"] == 0.0
    assert comments.marks("1600mは長いです。")["距離が合わない"] == 1.0
    assert comments.marks("馬場が合わなかったです。")["馬場が合わない"] == 1.0
