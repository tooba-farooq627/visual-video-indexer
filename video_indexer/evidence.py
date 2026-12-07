"""Build timestamped object-presence evidence from one indexed video."""
from .aggregate import OBJECTS


def session_evidence(records, video, object_name, minimum_seconds=1):
    """Require consecutive indexed bins, not frame-accurate visibility duration.

    Validate the selected video's records while streaming past other videos.
    A terminal error makes an unmet criterion inconclusive. Positive evidence
    from completed records remains usable, with partial coverage disclosed.
    """
    if not isinstance(video, str) or not video:
        raise ValueError("video must be a nonempty identifier")
    if object_name not in OBJECTS:
        raise ValueError(f"unsupported object: {object_name}")
    if type(minimum_seconds) is not int or minimum_seconds < 1:
        raise ValueError("minimum seconds must be a positive integer")

    found = closed = False
    indexed_seconds = observed_seconds = 0
    video_error = start = None
    intervals = []

    def finish_interval(end):
        nonlocal start
        if start is not None:
            if end - start >= minimum_seconds:
                intervals.append({"start_second": start, "end_second_exclusive": end,
                                  "indexed_seconds": end - start})
            start = None

    for row in records:
        if not isinstance(row, dict):
            raise ValueError("each result record must be a JSON object")
        if row.get("video") != video:
            if found:
                closed = True
            continue
        if closed:
            raise ValueError(f"repeated video group: {video}")
        found = True
        if video_error is not None:
            raise ValueError("record after video error")
        if "error" in row:
            if (set(row) != {"video", "error"} or not isinstance(row["error"], str)
                    or not row["error"]):
                raise ValueError("invalid video error record")
            video_error = row["error"]
            continue
        if set(row) != {"video", "second", "objects", "people"}:
            raise ValueError("incorrect second record fields")
        if type(row["second"]) is not int or row["second"] != indexed_seconds:
            raise ValueError(f"expected second {indexed_seconds} for {video}")
        objects = row["objects"]
        if (not isinstance(objects, list)
                or any(not isinstance(name, str) or name not in OBJECTS for name in objects)
                or len(set(objects)) != len(objects)):
            raise ValueError("invalid objects")
        if type(row["people"]) is not int or row["people"] < 0:
            raise ValueError("invalid people count")
        if row["people"] and "person" not in objects:
            raise ValueError("positive people count without person presence")
        if object_name in objects:
            observed_seconds += 1
            if start is None:
                start = indexed_seconds
        else:
            finish_interval(indexed_seconds)
        indexed_seconds += 1

    if not found:
        raise ValueError(f"video not found: {video}")
    finish_interval(indexed_seconds)
    status = "observed" if intervals else "inconclusive" if video_error is not None else "not_observed"
    index_status = "no_error_recorded"
    if video_error is not None:
        index_status = "partial" if indexed_seconds else "error"
    return {
        "video": video,
        "indexed_seconds": indexed_seconds,
        "index_status": index_status,
        "video_error": video_error,
        "time_basis": "indexed_second_bins",
        "criterion": {
            "object": object_name,
            "minimum_consecutive_indexed_seconds": minimum_seconds,
            "observed_indexed_seconds": observed_seconds,
            "status": status,
            "matching_intervals": intervals,
        },
    }
