"""
Item texts of KuaiRec 2.0 (kuairec_caption_category.csv): one string per video for the text encoder.

The file: UTF-8, one LF-terminated record per video, quoted fields where they hold commas.
Missing values are "UNKNOWN" or empty. Four captions contain a lone carriage return, which the
csv module would read as a line break, so records are split on LF only and the CR is removed.
"""
import csv

HEADER = ["video_id", "manual_cover_text", "caption", "topic_tag",
          "first_level_category_id", "first_level_category_name",
          "second_level_category_id", "second_level_category_name",
          "third_level_category_id", "third_level_category_name"]
CATEGORY_LEVELS = ["first_level_category_name", "second_level_category_name", "third_level_category_name"]
MISSING = "UNKNOWN"


def _value(field):
    """The field without surrounding whitespace; '' if it is missing."""
    field = field.strip()
    return "" if field == MISSING else field


def item_text(record):
    """
    The text of one record: 类别 (category levels), 封面 (cover text), 简介 (caption), short to
    long so the caption comes last. Empty category levels are skipped, empty parts are left out
    with their label, topic tags are not used (they almost always repeat the caption's hashtags).
    """
    categories = " ".join(v for v in (_value(record[c]) for c in CATEGORY_LEVELS) if v)
    parts = [("类别", categories), ("封面", _value(record["manual_cover_text"])), ("简介", _value(record["caption"]))]
    return "；".join(f"{label}：{value}" for label, value in parts if value)


def read_kuairec_texts(caption_path, video_ids):
    """
    Text of every video in video_ids, in that order.

    Args:
        caption_path: Path of kuairec_caption_category.csv.
        video_ids: Video ids of the dataset (from read_kuairec_interactions); entry i of the
            result belongs to model item id i.

    Returns:
        list of str (see item_text); "" for a video without any text.

    Raises:
        ValueError: if the header differs, a record has another number of fields, a video id
            occurs twice or a video of video_ids has no record.
    """
    with open(caption_path, encoding="utf-8", newline="") as f:
        lines = [line.replace("\r", "") for line in f.read().split("\n") if line]
    rows = csv.reader(lines)
    header = next(rows)
    if header != HEADER:
        raise ValueError(f"{caption_path}: expected the header {HEADER}, got {header}")

    texts = {}
    for fields in rows:
        if len(fields) != len(HEADER):
            raise ValueError(f"{caption_path}: a record has {len(fields)} fields, expected {len(HEADER)}: {fields[:2]}")
        record = dict(zip(HEADER, fields))
        video = int(record["video_id"])
        if video in texts:
            raise ValueError(f"{caption_path}: video {video} occurs twice")
        texts[video] = item_text(record)

    missing = [v for v in video_ids if v not in texts]
    if missing:
        raise ValueError(f"{caption_path}: {len(missing)} of {len(video_ids)} videos have no record, e.g. {missing[:5]}")
    return [texts[v] for v in video_ids]
