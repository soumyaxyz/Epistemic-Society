import json

from simulator.evaluation import copy_audit_writer_grid as CAW
from simulator.evaluation import rundir_to_jsonl as R


def _box(run, person, msgs):
    d = run / "mailboxes" / person
    d.mkdir(parents=True)
    (d / "messages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in msgs), encoding="utf-8")


def _runs(tmp_path):
    label = tmp_path / "writer-a"
    for seed in ("seed1000", "seed1001"):
        run = label / seed
        _box(run, "ann", [
            {"folder": "sent", "message_id": f"<a1.{seed}>", "subject": "Beds", "body": "Two beds open on 4W."},
            {"folder": "inbox", "message_id": f"<b1.{seed}>", "subject": "Re: Beds", "body": "Thanks."},
            {"folder": "sent", "message_id": f"<a2.{seed}>", "subject": "Empty", "body": "  \n"},
        ])
        # the same message in a second sender folder (e.g. a copy kept by a delegate) is counted once
        _box(run, "bob", [
            {"folder": "sent", "message_id": f"<a1.{seed}>", "subject": "Beds", "body": "Two beds open on 4W."},
            {"folder": "sent", "message_id": f"<b1.{seed}>", "subject": "Re: Beds", "body": "Thanks."},
        ])
    return label


def test_runs_under_accepts_a_run_or_a_directory_of_runs(tmp_path):
    label = _runs(tmp_path)
    assert [p.name for p in R.runs_under(label)] == ["seed1000", "seed1001"]
    assert R.runs_under(label / "seed1000") == [label / "seed1000"]
    assert R.runs_under(tmp_path / "missing") == []


def test_rows_are_sent_messages_once_with_text(tmp_path):
    label = _runs(tmp_path)
    rows = list(R.rows([label], model="writer-a", arm="meridian"))
    assert len(rows) == 4  # two non-empty sent messages per run, deduplicated by Message-ID
    assert {r["message_id"] for r in rows} == {"<a1.seed1000>", "<b1.seed1000>", "<a1.seed1001>", "<b1.seed1001>"}
    assert all(r["model"] == "writer-a" and r["arm"] == "meridian" and r["content"] == "sim" for r in rows)
    assert all(r["text"].strip() for r in rows)


def test_copy_audit_reads_converted_runs(tmp_path):
    label = _runs(tmp_path)
    grid = tmp_path / "grid"
    n = R.convert([label], "writer-a", "meridian", grid / "writer-a.jsonl")
    assert n == 4
    got = CAW.load_writer_grid(grid)
    assert len(got) == 4 and {g["condition"] for g in got} == {"writer-a|meridian"}


def test_cli_refuses_paths_without_runs(tmp_path, capsys):
    import pytest
    with pytest.raises(SystemExit):
        R.main([str(tmp_path), "--model", "m", "--out", str(tmp_path / "o.jsonl")])
    label = _runs(tmp_path)
    R.main([str(label), "--model", "m", "--arm", "w", "--out", str(tmp_path / "o.jsonl")])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == \
        {"out": str(tmp_path / "o.jsonl"), "runs": 2, "rows": 4}
