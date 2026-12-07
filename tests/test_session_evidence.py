import gzip
import json

import pytest

from scripts.session_evidence import main
from video_indexer.evidence import session_evidence


def record(second, objects=(), video="session:0"):
    return {"video": video, "second": second, "objects": list(objects), "people": 0}


def test_intervals_merge_consecutive_bins_filter_short_runs_and_close_at_end():
    rows = [record(i, ("cell phone",) if i in {1, 2, 4, 6, 7} else ()) for i in range(8)]
    rows = [record(0, video="other:0"), *rows, record(0, video="other:1")]
    report = session_evidence(iter(rows), "session:0", "cell phone", 2)
    assert report["indexed_seconds"] == 8
    assert report["index_status"] == "no_error_recorded"
    assert report["time_basis"] == "indexed_second_bins"
    assert report["criterion"] == {
        "object": "cell phone", "minimum_consecutive_indexed_seconds": 2,
        "observed_indexed_seconds": 5, "status": "observed",
        "matching_intervals": [
            {"start_second": 1, "end_second_exclusive": 3, "indexed_seconds": 2},
            {"start_second": 6, "end_second_exclusive": 8, "indexed_seconds": 2},
        ],
    }


def test_nonconsecutive_detections_do_not_satisfy_threshold():
    rows = [record(0, ("laptop",)), record(1), record(2, ("laptop",))]
    criterion = session_evidence(rows, "session:0", "laptop", 2)["criterion"]
    assert criterion["observed_indexed_seconds"] == 2
    assert criterion["status"] == "not_observed"
    assert criterion["matching_intervals"] == []


@pytest.mark.parametrize("rows,index_status,status", [
    ([record(0), {"video": "session:0", "error": "decode failed"}], "partial", "inconclusive"),
    ([{"video": "session:0", "error": "decode failed"}], "error", "inconclusive"),
    ([record(0, ("laptop",)), {"video": "session:0", "error": "decode failed"}], "partial", "observed"),
])
def test_decode_errors_disclose_partial_evidence_without_false_negative(rows, index_status, status):
    report = session_evidence(rows, "session:0", "laptop")
    assert report["index_status"] == index_status
    assert report["criterion"]["status"] == status
    assert report["video_error"] == "decode failed"


@pytest.mark.parametrize("rows", [
    [record(1)],
    [record(0), record(0)],
    [record(0), record(2)],
    [record(0), record(0, video="other:0"), record(1)],
    [{"video": "session:0", "error": "failed"}, record(0)],
    [{"video": "session:0", "error": ""}],
    [{**record(0), "people": True}],
    [{**record(0), "people": 1}],
    [record(0, ("cat",))],
    [record(0, ("laptop", "laptop"))],
    [{**record(0), "objects": [None]}],
    [{**record(0), "second": False}],
    [{**record(0), "extra": True}],
    [[]],
])
def test_rejects_invalid_selected_video_records(rows):
    with pytest.raises(ValueError):
        session_evidence(rows, "session:0", "laptop")


@pytest.mark.parametrize("minimum", [0, -1, True, 1.5])
def test_rejects_invalid_minimum(minimum):
    with pytest.raises(ValueError, match="positive integer"):
        session_evidence([record(0)], "session:0", "laptop", minimum)


def test_unknown_video_and_unsupported_object_are_rejected():
    with pytest.raises(ValueError, match="video not found"):
        session_evidence([record(0)], "missing", "laptop")
    with pytest.raises(ValueError, match="unsupported object"):
        session_evidence([record(0)], "session:0", "cat")


@pytest.mark.parametrize("compressed", [False, True])
def test_cli_reads_plain_and_gzip_and_writes_report(tmp_path, capsys, compressed):
    source = tmp_path / ("results.jsonl.gz" if compressed else "results.jsonl")
    opener = gzip.open if compressed else open
    with opener(source, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(record(0, ("cell phone",))) + "\n")
    args = ["--results", str(source), "--video", "session:0", "--object", "cell phone"]
    assert main(args) == 0
    stdout = json.loads(capsys.readouterr().out)
    assert stdout["criterion"]["status"] == "observed"
    output = tmp_path / "reports/evidence.json"
    assert main([*args, "--output", str(output)]) == 0
    assert json.loads(output.read_text()) == stdout
    with pytest.raises(SystemExit) as error:
        main([*args, "--output", str(output)])
    assert error.value.code == 2
    assert json.loads(output.read_text()) == stdout


@pytest.mark.parametrize("contents", ["not JSON\n", json.dumps(record(1)) + "\n"])
def test_cli_invalid_input_does_not_create_report(tmp_path, capsys, contents):
    source, output = tmp_path / "input.jsonl", tmp_path / "report.json"
    source.write_text(contents)
    with pytest.raises(SystemExit) as error:
        main(["--results", str(source), "--video", "session:0", "--object", "laptop",
              "--output", str(output)])
    assert error.value.code == 2
    assert not output.exists()
    assert "error:" in capsys.readouterr().err
