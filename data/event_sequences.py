"""
Rules that turn the events of a dataset into user sequences, shared by the interaction readers:
the k-core of users and items, the model item ids, the order of a user's events and the
collapse of consecutive repeats. A reader selects the events (file, window, filters) and
passes them to build_sequences.
"""
import math
from collections import Counter


def k_core(pairs, k):
    """
    The largest subset of the distinct (user, item) pairs in which every user has at least k
    items and every item at least k users. Removing a pair can push another user or item
    below k, so the filter repeats until nothing changes.
    """
    while True:
        n_items = Counter(user for user, _ in pairs)
        n_users = Counter(item for _, item in pairs)
        kept = {(user, item) for user, item in pairs if n_items[user] >= k and n_users[item] >= k}
        if len(kept) == len(pairs):
            return kept
        pairs = kept


def build_sequences(events, k):
    """
    Keep the k-core of the events and order each user's events into a sequence.

    Args:
        events: iterable of (user id as int, raw item id, time). Raw item ids are all of one
            type (str or int) and are sorted in that type's natural order. Times are Unix
            seconds, int or float.
        k: Users need at least k distinct items and items at least k distinct users (see
            k_core); every event of a kept (user, item) pair stays.

    A user's events are ordered by their exact time, events of the same time by item id. Then
    every run of the same item keeps only its first event (Gusak et al. 2025, "Time to Split",
    eliminate consecutive repeated items); a later event of the item after another item stays.

    Returns:
        (sequences, item_ids):
        item_ids: the raw ids of the surviving items, sorted. An item's position in this list
            is its model item id (0 to len(item_ids) - 1), the id the rest of the pipeline
            uses, e.g. as the item's row in the feature matrix.
        sequences: one (user id, model item ids, times) tuple per surviving user, sorted by
            user id. The model item ids are in the user's event order; the times are the
            events' Unix seconds, rounded down to whole seconds.

    Raises:
        ValueError: if no event survives the k-core.
    """
    events = list(events)
    pairs = k_core({(user, item) for user, item, _ in events}, k)
    events = [e for e in events if (e[0], e[1]) in pairs]
    if not events:
        raise ValueError(f"no event survives the {k}-core")

    item_ids = sorted({item for _, item in pairs})
    item_id = {item: i for i, item in enumerate(item_ids)}
    by_user = {}
    for user, item, t in events:
        by_user.setdefault(user, []).append((t, item_id[item]))

    sequences = []
    for user in sorted(by_user):
        # model item ids follow the raw id order, so the tuple order is exact time, then item id
        rows = sorted(by_user[user])
        # remove consecutive repeats of the same item, keeping only the first event (after the k-core)
        rows = [row for i, row in enumerate(rows) if i == 0 or row[1] != rows[i - 1][1]]
        sequences.append((user, [item for _, item in rows], [math.floor(t) for t, _ in rows]))
    return sequences, item_ids
