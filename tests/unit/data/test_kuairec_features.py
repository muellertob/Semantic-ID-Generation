"""
Tests for data/kuairec_features.py on tiny kuairec_caption_category.csv files (UTF-8, the file's
header, records written in the order 11, 9, 10).

CAPS (category ids are irrelevant and written as -124):

    video  cover text   caption     tags    level 1  level 2   level 3
    11     UNKNOWN      第三        []       美食     UNKNOWN   UNKNOWN
    9      封面九        简介九     "[甲,乙]"  宠物     宠物日常  宠物狗
    10     UNKNOWN      (empty)     []       美食     美食教程  UNKNOWN

Texts: TEXT_9, TEXT_10, TEXT_11 below.
"""
import pytest

from data.kuairec_features import read_kuairec_texts

HEADER = ("video_id,manual_cover_text,caption,topic_tag,first_level_category_id,first_level_category_name,"
          "second_level_category_id,second_level_category_name,third_level_category_id,third_level_category_name")
TEXT_9 = "类别：宠物 宠物日常 宠物狗；封面：封面九；简介：简介九"
TEXT_10 = "类别：美食 美食教程"
TEXT_11 = "类别：美食；简介：第三"


def record(video, cover, caption, tags, level_1, level_2, level_3):
    return f"{video},{cover},{caption},{tags},-124,{level_1},-124,{level_2},-124,{level_3}"


CAPS = {
    11: record(11, "UNKNOWN", "第三", "[]", "美食", "UNKNOWN", "UNKNOWN"),
    9: record(9, "封面九", "简介九", '"[甲,乙]"', "宠物", "宠物日常", "宠物狗"),
    10: record(10, "UNKNOWN", "", "[]", "美食", "美食教程", "UNKNOWN"),
}


def read(tmp_path, video_ids, changes=None, extra=(), header=HEADER):
    """CAPS with records replaced by changes (video -> record) and extra records appended."""
    records = [(changes or {}).get(video, text) for video, text in CAPS.items()] + list(extra)
    path = tmp_path / "kuairec_caption_category.csv"
    path.write_bytes("".join(line + "\n" for line in [header] + records).encode("utf-8"))
    return read_kuairec_texts(path, video_ids)


def test_entry_i_is_the_text_of_video_ids_i(tmp_path):
    # the file lists 11, 9, 10; reading in file order would give video 11's text to video 9
    assert read(tmp_path, [9, 10, 11]) == [TEXT_9, TEXT_10, TEXT_11]


def test_videos_not_in_video_ids_are_skipped_without_a_gap(tmp_path):
    # the file has every video, a dataset window keeps only some
    assert read(tmp_path, [9, 11]) == [TEXT_9, TEXT_11]


def test_full_template_puts_category_cover_and_caption_in_this_order(tmp_path):
    # short to long, so the caption comes last
    assert read(tmp_path, [9]) == ["类别：宠物 宠物日常 宠物狗；封面：封面九；简介：简介九"]


def test_empty_parts_are_left_out_with_their_label(tmp_path):
    # UNKNOWN cover and empty caption: no "封面：UNKNOWN", no dangling "简介："
    assert read(tmp_path, [10]) == ["类别：美食 美食教程"]


def test_unknown_category_levels_are_skipped(tmp_path):
    # levels 2 and 3 are UNKNOWN
    assert read(tmp_path, [11]) == ["类别：美食；简介：第三"]


def test_tags_are_not_used(tmp_path):
    # tags 甲 and 乙 are not in video 9's caption and still do not appear
    assert read(tmp_path, [9]) == [TEXT_9]


def test_item_without_any_text_gets_an_empty_string(tmp_path):
    # such items still need a row
    empty = record(12, "UNKNOWN", "", "[]", "UNKNOWN", "UNKNOWN", "UNKNOWN")
    assert read(tmp_path, [12], extra=[empty]) == [""]


def test_carriage_return_inside_a_caption_does_not_split_the_record(tmp_path):
    # the csv module would read the lone CR as a line break and shift every later field
    changed = {9: record(9, "封面九", "简介\r九", '"[甲,乙]"', "宠物", "宠物日常", "宠物狗")}
    assert read(tmp_path, [9], changes=changed) == [TEXT_9]


def test_whitespace_is_stripped_and_whitespace_only_is_empty(tmp_path):
    # a trailing space is dropped; a caption of spaces must not give "简介："
    changed = {9: record(9, "封面九", "简介九 ", '"[甲,乙]"', "宠物", "宠物日常", "宠物狗"),
               10: record(10, "UNKNOWN", "  ", "[]", "美食", "美食教程", "UNKNOWN")}
    assert read(tmp_path, [9, 10], changes=changed) == [TEXT_9, TEXT_10]


def test_quoted_field_with_a_comma_stays_one_field(tmp_path):
    # a split on "," would shift the fields
    changed = {9: record(9, "封面九", '"简介,九"', '"[甲,乙]"', "宠物", "宠物日常", "宠物狗")}
    assert read(tmp_path, [9], changes=changed) == ["类别：宠物 宠物日常 宠物狗；封面：封面九；简介：简介,九"]


def test_video_without_a_record_raises(tmp_path):
    # an empty or shifted text would be silent
    with pytest.raises(ValueError, match="1 of 2 videos have no record"):
        read(tmp_path, [9, 12])


def test_video_id_twice_raises(tmp_path):
    # which of the two texts is right is unknown
    with pytest.raises(ValueError, match="video 9 occurs twice"):
        read(tmp_path, [9], extra=[CAPS[9]])


def test_another_header_raises(tmp_path):
    # another CSV of the archive (item_categories.csv)
    with pytest.raises(ValueError, match="expected the header"):
        read(tmp_path, [9], header="video_id,feat")


def test_record_with_another_number_of_fields_raises(tmp_path):
    # a broken record would mix the fields up
    with pytest.raises(ValueError, match="has 9 fields"):
        read(tmp_path, [9], changes={10: CAPS[10].rsplit(",", 1)[0]})
