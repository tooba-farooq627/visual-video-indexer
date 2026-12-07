"""Export visual evidence for one training session from existing JSONL results."""
import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from video_indexer.aggregate import OBJECTS
from video_indexer.evidence import session_evidence


def result_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"invalid JSON on line {number}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Existing .jsonl or .jsonl.gz results")
    parser.add_argument("--video", required=True, help="Exact video identifier from the index")
    parser.add_argument("--object", choices=OBJECTS, required=True, dest="object_name")
    parser.add_argument("--min-consecutive-seconds", type=int, default=1,
                        help="Minimum consecutive indexed second records (default: 1)")
    parser.add_argument("--output", type=Path, help="Fresh JSON output path; defaults to stdout")
    args = parser.parse_args(argv)
    if args.min_consecutive_seconds < 1:
        parser.error("--min-consecutive-seconds must be positive")
    if args.output and args.output.exists():
        parser.error("output already exists; choose a fresh path")
    try:
        report = session_evidence(result_records(args.results), args.video,
                                  args.object_name, args.min_consecutive_seconds)
        serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(serialized)
        else:
            sys.stdout.write(serialized)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
