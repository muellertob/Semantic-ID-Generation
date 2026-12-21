"""
Reader for the viewing events of KuaiRec 2.0 (big_matrix.csv).

The file: comma-separated, the header below, one row per view (some rows twice).
timestamp is Unix seconds with up to three decimals; time is the same instant in Beijing time
(UTC+8). The date column is wrong for some rows and is not used.
"""
import csv
import math
from datetime import datetime, timedelta, timezone

from data.event_sequences import build_sequences

HEADER = ["user_id", "video_id", "play_duration", "video_duration", "time", "date", "timestamp", "watch_ratio"]
USER, VIDEO, TIMESTAMP, WATCH_RATIO = (HEADER.index(c) for c in ("user_id", "video_id", "timestamp", "watch_ratio"))
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
BEIJING = timezone(timedelta(hours=8))


def _bound_seconds(name, bound):
    """Unix seconds of a window bound 'YYYY-MM-DD HH:MM:SS' given in Beijing time."""
    try:
        parsed = datetime.strptime(bound, TIME_FORMAT)
        valid = parsed.strftime(TIME_FORMAT) == bound
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a timestamp 'YYYY-MM-DD HH:MM:SS', got {bound!r}")
    return int(parsed.replace(tzinfo=BEIJING).timestamp())


def read_kuairec_interactions(matrix_path, start, end, min_watch_ratio, k):
    """
    Read the positive views of a time window and keep the k-core of their users and videos.

    Args:
        matrix_path: Path of big_matrix.csv.
        start, end: First and last second of the window, both inclusive, as
            "YYYY-MM-DD HH:MM:SS" in Beijing time. A view is inside if its timestamp, rounded
            down to whole seconds, is.
        min_watch_ratio: A view is positive if its watch_ratio column is at least this value.
        k: Minimum distinct videos per user and distinct users per video, counted over the
            positive views inside the window.

    The rest (k-core, item ids, order by exact timestamp, merging consecutive repeats and
    duplicate rows, whole-second times) is data.event_sequences.build_sequences.

    Returns:
        (sequences, video_ids) from build_sequences, with int video ids.

    Raises:
        ValueError: if a bound is not a full timestamp, the header differs or no view survives.
    """
    lo, hi = _bound_seconds("start", start), _bound_seconds("end", end)

    events = []  # (user, video, exact timestamp) of the positive views inside the window
    with open(matrix_path, newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header != HEADER:
            raise ValueError(f"{matrix_path}: expected the header {HEADER}, got {header}")
        for row in rows:
            t = float(row[TIMESTAMP])
            if lo <= math.floor(t) <= hi and float(row[WATCH_RATIO]) >= min_watch_ratio:
                events.append((int(row[USER]), int(row[VIDEO]), t))

    try:
        return build_sequences(events, k)
    except ValueError as e:
        # an empty result means a wrong file or window, so name both
        raise ValueError(f"{matrix_path}, {start} to {end}: {e}") from e
