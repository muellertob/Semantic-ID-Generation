"""
Unit tests for data/event_sequences.py on small in-memory event lists, k = 2 unless stated.

BLOCK is the smallest 2-core (2 users x 2 items); user 2 has C before A, so time order and item
order differ. Every fixture is BLOCK plus or with a change.

    user  item  time
    1     A     5
    1     C     6
    2     C     7
    2     A     8

BLOCK result: item_ids [A, C]; model item ids are the positions in that list (A = 0, C = 1).
"""
import pytest

from data.event_sequences import build_sequences

BLOCK = [(1, "A", 5), (1, "C", 6), (2, "C", 7), (2, "A", 8)]
USER_1 = (1, [0, 1], [5, 6])
USER_2 = (2, [1, 0], [7, 8])
EXPECTED = ([USER_1, USER_2], ["A", "C"])


def test_input_order_does_not_change_the_result():
    # raw files are not in time order; catches ids by first appearance and users in input order
    assert build_sequences(BLOCK[::-1], k=2) == EXPECTED


def test_users_are_ordered_by_numeric_id():
    # a text sort would put 10 before 2
    events = [(10, item, t) for _, item, t in BLOCK[:2]] + BLOCK[2:]
    assert build_sequences(events, k=2) == ([USER_2, (10, [0, 1], [5, 6])], ["A", "C"])


def test_equal_times_of_one_user_are_ordered_by_item_id():
    # the order of tied events in a file is arbitrary, so ties break by item id
    events = [(1, "C", 5), (1, "A", 5)] + BLOCK[2:]
    assert build_sequences(events, k=2) == ([(1, [0, 1], [5, 5]), USER_2], ["A", "C"])


def test_repeat_after_another_item_stays():
    # only consecutive repeats go; one event per (user, item) pair would drop this event
    assert build_sequences(BLOCK + [(1, "A", 9)], k=2) == ([(1, [0, 1, 0], [5, 6, 9]), USER_2], ["A", "C"])


def test_run_of_the_same_item_keeps_only_its_first_event():
    # user 1 has A, C, C, C: a repeat would be a target that copies the last input; C keeps time 6
    assert build_sequences(BLOCK + [(1, "C", 9), (1, "C", 10)], k=2) == EXPECTED


def test_runs_are_formed_after_the_core():
    # user 1 has A, C, B, C; B has one distinct user and goes, which makes the two C events neighbours
    assert build_sequences(BLOCK + [(1, "B", 9), (1, "C", 10)], k=2) == EXPECTED


def test_identical_events_are_one_event():
    # identical events are neighbours after the ordering, so they form a run
    assert build_sequences(BLOCK + [(1, "A", 5)], k=2) == EXPECTED


def test_user_threshold_counts_distinct_items_not_events():
    # three events on one item are one distinct item, below k
    assert build_sequences(BLOCK + [(3, "A", 9), (3, "A", 10), (3, "A", 11)], k=2) == EXPECTED


def test_item_threshold_counts_distinct_users_and_ids_have_no_gap():
    # B has one distinct user and goes, its user stays; B sorts between A and C, yet C keeps id 1
    assert build_sequences(BLOCK + [(1, "B", 9), (1, "B", 10), (1, "B", 11)], k=2) == EXPECTED


def test_filter_repeats_until_nothing_changes():
    # user 4 goes, then D, then user 3; a single pass leaves user 3 in
    assert build_sequences(BLOCK + [(3, "A", 9), (3, "D", 10), (4, "D", 11)], k=2) == EXPECTED


def test_empty_result_raises():
    # every count in BLOCK is 2, below k = 3; an empty dataset means a wrong file or window
    with pytest.raises(ValueError, match="survives the 3-core"):
        build_sequences(BLOCK, k=3)


def test_fractional_times_order_the_events_and_become_whole_seconds():
    # C at 5.2 comes before A at 5.7; ordering by whole seconds, then item id, would put A first.
    # The output keeps whole Unix seconds like every other dataset, so 5.2 and 5.7 become 5.
    events = [(1, "C", 5.2), (1, "A", 5.7)] + BLOCK[2:]
    assert build_sequences(events, k=2) == ([(1, [1, 0], [5, 5]), USER_2], ["A", "C"])


def test_integer_item_ids_sort_numerically():
    # A -> 10, C -> 9: as text "10" would sort before "9"
    events = [(user, {"A": 10, "C": 9}[item], t) for user, item, t in BLOCK]
    assert build_sequences(events, k=2) == ([(1, [1, 0], [5, 6]), (2, [0, 1], [7, 8])], [9, 10])
