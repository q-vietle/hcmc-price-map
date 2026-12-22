"""Unit tests for pipeline orchestrator (src/db/run_pipeline.py):
per-step status tracking and resume-from-failure. No live DB needed --
every step is overridden via `step_fns` rather than exercising the real
ingest/extract/export functions (those are tested elsewhere).
"""

from src.db.run_pipeline import StepStatus, load_state, run_pipeline


def test_run_pipeline_records_success_for_every_step_in_order(tmp_path):
    calls = []
    step_fns = {
        "ingest": lambda: (calls.append("ingest"), {"new_or_changed": 3})[1],
        "extract": lambda: (calls.append("extract"), {"processed": 3})[1],
        "export": lambda: (calls.append("export"), {"row_count": 3})[1],
    }

    state = run_pipeline(
        run_id="test_run_001", raw_jsonl=tmp_path / "x.jsonl", export_dir=tmp_path / "out",
        state_dir=tmp_path / "state", step_fns=step_fns,
    )

    assert calls == ["ingest", "extract", "export"]
    assert all(state.steps[name].status == StepStatus.SUCCESS for name in ("ingest", "extract", "export"))
    assert state.steps["export"].detail == {"row_count": 3}
    assert state.finished_at is not None


def test_run_pipeline_stops_at_first_failure_and_does_not_run_later_steps(tmp_path):
    calls = []
    step_fns = {
        "ingest": lambda: calls.append("ingest") or {"ok": True},
        "extract": lambda: (_ for _ in ()).throw(RuntimeError("extraction blew up")),
        "export": lambda: calls.append("export") or {"ok": True},
    }

    state = run_pipeline(
        run_id="test_run_002", raw_jsonl=tmp_path / "x.jsonl", export_dir=tmp_path / "out",
        state_dir=tmp_path / "state", step_fns=step_fns,
    )

    assert calls == ["ingest"]  # export never attempted
    assert state.steps["ingest"].status == StepStatus.SUCCESS
    assert state.steps["extract"].status == StepStatus.FAILED
    assert "extraction blew up" in state.steps["extract"].error
    assert "export" not in state.steps  # never even recorded as pending/skipped


def test_run_pipeline_resume_skips_already_successful_steps(tmp_path):
    calls = []
    state_dir = tmp_path / "state"

    failing_step_fns = {
        "ingest": lambda: calls.append("ingest-1") or {"ok": True},
        "extract": lambda: (_ for _ in ()).throw(RuntimeError("first attempt fails")),
        "export": lambda: calls.append("export-1") or {"ok": True},
    }
    run_pipeline(
        run_id="test_run_003", raw_jsonl=tmp_path / "x.jsonl", export_dir=tmp_path / "out",
        state_dir=state_dir, step_fns=failing_step_fns,
    )
    assert calls == ["ingest-1"]

    succeeding_step_fns = {
        "ingest": lambda: calls.append("ingest-2") or {"ok": True},
        "extract": lambda: calls.append("extract-2") or {"processed": 1},
        "export": lambda: calls.append("export-2") or {"ok": True},
    }
    state = run_pipeline(
        run_id="test_run_003", raw_jsonl=tmp_path / "x.jsonl", export_dir=tmp_path / "out",
        state_dir=state_dir, step_fns=succeeding_step_fns, resume=True,
    )

    # ingest was already SUCCESS -- must not be re-invoked on resume.
    assert "ingest-2" not in calls
    assert calls == ["ingest-1", "extract-2", "export-2"]
    assert state.steps["ingest"].status == StepStatus.SKIPPED
    assert state.steps["extract"].status == StepStatus.SUCCESS
    assert state.steps["export"].status == StepStatus.SUCCESS


def test_run_pipeline_skips_unconfigured_steps_with_reason(tmp_path):
    # No raw_jsonl and no export_dir given -- ingest/export have no
    # backing function and must be recorded SKIPPED, not silently
    # omitted or treated as failures.
    state = run_pipeline(
        run_id="test_run_004", raw_jsonl=None, export_dir=None, state_dir=tmp_path / "state",
        step_fns={"extract": lambda: {"processed": 0}},
    )

    assert state.steps["ingest"].status == StepStatus.SKIPPED
    assert state.steps["extract"].status == StepStatus.SUCCESS
    assert state.steps["export"].status == StepStatus.SKIPPED
    assert state.steps["ingest"].detail == {"reason": "not configured for this run"}


def test_load_state_round_trips_from_disk(tmp_path):
    state_dir = tmp_path / "state"
    run_pipeline(
        run_id="test_run_005", raw_jsonl=None, export_dir=None, state_dir=state_dir,
        step_fns={"extract": lambda: {"processed": 2}},
    )

    loaded = load_state("test_run_005", state_dir=state_dir)
    assert loaded is not None
    assert loaded.run_id == "test_run_005"
    assert loaded.steps["extract"].status == StepStatus.SUCCESS
    assert loaded.steps["extract"].detail == {"processed": 2}


def test_load_state_returns_none_for_unknown_run_id(tmp_path):
    assert load_state("does_not_exist", state_dir=tmp_path / "state") is None
