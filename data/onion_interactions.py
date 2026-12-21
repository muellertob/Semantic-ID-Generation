"""
Reader for the listening events of Music4All-Onion (userid_trackid_timestamp.tsv.bz2).

Specific to this file: tab-separated with CRLF line ends and the header user_id, track_id,
timestamp; one row per listening event, in no particular order; timestamps are strings
"YYYY-MM-DD HH:MM:SS" without a time zone.
"""
import bz2
from datetime import datetime, timezone

from data.event_sequences import build_sequences

HEADER = ["user_id", "track_id", "timestamp"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _check_bound(name, bound):
    """Raise a ValueError unless bound is a timestamp exactly as the file stores them."""
    try:
        valid = datetime.strptime(bound, TIME_FORMAT).strftime(TIME_FORMAT) == bound
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a timestamp 'YYYY-MM-DD HH:MM:SS', got {bound!r}")


def _unix(timestamp):
    """Unix seconds of a stored timestamp, read as UTC."""
    return int(datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).timestamp())


def read_onion_interactions(events_path, start, end, k):
    """
    Read the listening events of a time window and keep the k-core of its users and tracks.

    Args:
        events_path: Path of userid_trackid_timestamp.tsv.bz2.
        start, end: First and last timestamp of the window, both inclusive, in the stored
            format "YYYY-MM-DD HH:MM:SS". They are compared with the stored strings; for
            this fixed-width format the string order is the time order.
        k: Users need at least k distinct tracks and tracks at least k distinct users,
            counted inside the window.

    Timestamps are read as UTC. The k-core, the item ids, the order of a user's events (time,
    then track id) and the removal of consecutive repeats follow
    data.event_sequences.build_sequences.

    Returns:
        (sequences, track_ids) as build_sequences returns them: track_ids are the surviving
        track ids in ascending order, sequences hold (user id, model item ids, unix times)
        per user. Raises a ValueError if a bound is not a full timestamp, if the file has
        another header or if no event survives.
    """
    _check_bound("start", start)
    _check_bound("end", end)

    events = []  # (user, track, unix time) of the rows inside the window
    with bz2.open(events_path, "rt", newline="") as f:
        header = next(f).rstrip("\r\n").split("\t")
        if header != HEADER:
            raise ValueError(f"{events_path}: expected the header {HEADER}, got {header}")
        for line in f:
            user, track, timestamp = line.rstrip("\r\n").split("\t")
            if start <= timestamp <= end:
                events.append((int(user), track, _unix(timestamp)))

    try:
        return build_sequences(events, k)
    except ValueError as e:
        # name the file and window: an empty result means one of them is wrong
        raise ValueError(f"{events_path}, {start} to {end}: {e}") from e
