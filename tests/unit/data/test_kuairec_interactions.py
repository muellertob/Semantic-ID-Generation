"""
Tests for data/kuairec_interactions.py on tiny big_matrix.csv files. Only what the reader adds
(window, watch-ratio filter, file format); the sequence rules are tested in test_event_sequences.py.
Window 2020-08-01 00:00:00 to 2020-08-10 23:59:59 Beijing time, min_watch_ratio 1.0, k = 2.

KBLOCK: 2 users x 2 videos, watch ratio 1.5; user 2 sees 10 before 9.

    user  video  timestamp       Beijing time
    1     9      1596261600.250  2020-08-01 14:00:00.250
    1     10     1596348000.500  2020-08-02 14:00:00.500
    2     10     1596434400.000  2020-08-03 14:00:00.000
    2     9      1596520800.750  2020-08-04 14:00:00.750

Result: video_ids [9, 10], so item id 0 = video 9 and 1 = video 10.

Other timestamps, in Beijing time:
    1596211200             Aug 1 00:00:00, the window start
    1597075199             Aug 10 23:59:59, the last second of the window
    1596222000             Aug 1 03:00:00 (Jul 31 19:00:00 in UTC)
    AUG_5, AUG_6, AUG_12   Aug 5, 6 and 12 at 14:00 (Aug 12 is after the window)
"""
from datetime import datetime, timedelta, timezone

import pytest

from data.kuairec_interactions import read_kuairec_interactions

HEADER = "user_id,video_id,play_duration,video_duration,time,date,timestamp,watch_ratio"
BEIJING = timezone(timedelta(hours=8))
KBLOCK = [(1, 9, "1596261600.250"), (1, 10, "1596348000.500"), (2, 10, "1596434400.000"), (2, 9, "1596520800.750")]
USER_1 = (1, [0, 1], [1596261600, 1596348000])
USER_2 = (2, [1, 0], [1596434400, 1596520800])
EXPECTED = ([USER_1, USER_2], [9, 10])
AUG_5 = "1596607200.000"
AUG_6 = "1596693600.000"
AUG_12 = "1597212000.000"


def line(user, video, timestamp, watch_ratio=1.5, date=None):
    """One file row; time and date follow the timestamp unless date is given."""
    moment = datetime.fromtimestamp(float(timestamp), BEIJING)
    date = date or moment.strftime("%Y%m%d")
    time = moment.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return f"{user},{video},{int(watch_ratio * 10000)},10000,{time},{date},{timestamp},{watch_ratio}"


def read(tmp_path, rows, header=HEADER, end="2020-08-10 23:59:59", k=2):
    path = tmp_path / "big_matrix.csv"
    path.write_text("".join(text + "\n" for text in [header] + rows))
    return read_kuairec_interactions(path, "2020-08-01 00:00:00", end, 1.0, k)


def block(*changes):
    """KBLOCK as file rows; each change is an (index, row) pair that replaces a row."""
    replaced = dict(changes)
    return [replaced.get(i, line(*row)) for i, row in enumerate(KBLOCK)]


def test_timestamps_become_whole_unix_seconds(tmp_path):
    # output times are whole seconds: the floor of the decimal timestamp
    assert read(tmp_path, block()) == EXPECTED


def test_window_bounds_are_beijing_time(tmp_path):
    # 03:00 Beijing is 19:00 UTC the day before: bounds read as UTC would drop it
    rows = block((0, line(1, 9, "1596222000.000")))
    assert read(tmp_path, rows) == ([(1, [0, 1], [1596222000, 1596348000]), USER_2], [9, 10])


def test_window_start_is_inclusive(tmp_path):
    # the first second counts, fraction included
    rows = block((0, line(1, 9, "1596211200.500")))
    assert read(tmp_path, rows) == ([(1, [0, 1], [1596211200, 1596348000]), USER_2], [9, 10])


def test_event_before_window_start_is_dropped(tmp_path):
    # 1 ms too early
    assert read(tmp_path, block() + [line(1, 10, "1596211199.999")]) == EXPECTED


def test_window_end_is_inclusive_up_to_its_last_millisecond(tmp_path):
    # the whole last second counts; comparing the raw decimal with the bound would drop it
    rows = block((3, line(2, 9, "1597075199.999")))
    assert read(tmp_path, rows) == ([USER_1, (2, [1, 0], [1596434400, 1597075199])], [9, 10])


def test_event_after_window_end_is_dropped(tmp_path):
    # midnight of Aug 11 is outside
    assert read(tmp_path, block() + [line(2, 10, "1597075200.000")]) == EXPECTED


def test_date_column_is_ignored(tmp_path):
    # only the timestamp decides; the date column is wrong for some rows
    rows = block((0, line(1, 9, "1596261600.250", date="20200731")))
    assert read(tmp_path, rows) == EXPECTED


def test_watch_ratio_equal_to_the_threshold_is_positive(tmp_path):
    # the rule is >= 1; with >, user 2 keeps one video and nothing survives
    rows = block((3, line(2, 9, "1596520800.750", watch_ratio=1.0)))
    assert read(tmp_path, rows) == EXPECTED


def test_watch_ratio_below_the_threshold_is_dropped_before_the_core(tmp_path):
    # user 3 has only one positive video; filtering after the core would keep them
    rows = block() + [line(3, 9, AUG_5), line(3, 10, AUG_6, watch_ratio=0.99)]
    assert read(tmp_path, rows) == EXPECTED


def test_core_is_counted_inside_the_window(tmp_path):
    # user 3's Aug 12 event is outside, so they have only one video
    rows = block() + [line(3, 9, AUG_5), line(3, 10, AUG_12)]
    assert read(tmp_path, rows) == EXPECTED


def test_exact_duplicate_rows_are_one_event(tmp_path):
    # the file holds exact duplicate rows
    assert read(tmp_path, block() + [line(*KBLOCK[0])]) == EXPECTED


def test_milliseconds_order_events_of_the_same_second(tmp_path):
    # 10 at .100 comes before 9 at .900; sorting by whole seconds would put 9 first
    rows = block((0, line(1, 10, "1596261600.100")), (1, line(1, 9, "1596261600.900")))
    assert read(tmp_path, rows) == ([(1, [1, 0], [1596261600, 1596261600]), USER_2], [9, 10])


def test_bound_that_is_not_a_full_timestamp_raises(tmp_path):
    # a date-only end would cut the last day
    with pytest.raises(ValueError, match="end must be a timestamp"):
        read(tmp_path, block(), end="2020-08-10")


def test_file_with_another_header_raises(tmp_path):
    # another CSV of the archive (item_daily_features.csv)
    with pytest.raises(ValueError, match="expected the header"):
        read(tmp_path, block(), header="video_id,date,author_id")


def test_empty_result_raises(tmp_path):
    # every count in KBLOCK is 2 < 3
    with pytest.raises(ValueError, match="survives the 3-core"):
        read(tmp_path, block(), k=3)
