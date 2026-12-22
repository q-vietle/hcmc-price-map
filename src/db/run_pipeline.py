"""Run ingest, extract and export in order, and resume after a failure.

    python -m src.db.run_pipeline --run-id nightly --raw-jsonl listings.jsonl --export-dir data/processed/db_snapshots
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from src.db.export import export_validated_snapshot
from src.db.pipeline import ingest_raw_jsonl, run_extraction_for_pending

RUN_STATE_DIR = Path("data/processed/pipeline_runs")

# Fixed order -- see module docstring for why resolve/aggregate/enrich/
# model are deliberately not steps here yet.
STEP_ORDER = ("ingest", "extract", "export")


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepResult:
    name: str
    status: StepStatus
    detail: Optional[dict] = None
    error: Optional[str] = None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class RunState:
    run_id: str
    started_at: str
    steps: dict = field(default_factory=dict)  # name -> StepResult
    finished_at: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "steps": {name: result.as_dict() for name, result in self.steps.items()},
        }

    def succeeded(self, name: str) -> bool:
        result = self.steps.get(name)
        return result is not None and result.status == StepStatus.SUCCESS


def _state_path(run_id: str, state_dir: Path) -> Path:
    return state_dir / f"run_{run_id}.json"


def _save_state(state: RunState, state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    _state_path(state.run_id, state_dir).write_text(
        json.dumps(state.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_state(run_id: str, state_dir: Path = RUN_STATE_DIR) -> Optional[RunState]:
    path = _state_path(run_id, state_dir)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = {
        name: StepResult(
            name=s["name"], status=StepStatus(s["status"]), detail=s.get("detail"), error=s.get("error")
        )
        for name, s in data["steps"].items()
    }
    return RunState(
        run_id=data["run_id"], started_at=data["started_at"], steps=steps, finished_at=data.get("finished_at")
    )


def run_pipeline(
    run_id: str,
    raw_jsonl: Optional[Path] = None,
    export_dir: Optional[Path] = None,
    use_llm: bool = True,
    resume: bool = False,
    state_dir: Path = RUN_STATE_DIR,
    step_fns: Optional[dict] = None,
) -> RunState:
    """Runs ingest -> extract -> export in order (see STEP_ORDER).

    step_fns lets a test (or a future step-set extension) override which
    callable backs a given step name, without needing to monkeypatch
    module-level imports -- production code never needs to pass this.

    resume=True: a step already recorded SUCCESS in a prior run of this
    SAME run_id is skipped rather than re-run -- "chay tiep tu buoc
    loi", not "always start over from ingest".
    """
    fns = {
        "ingest": (lambda: ingest_raw_jsonl(str(raw_jsonl))) if raw_jsonl is not None else None,
        "extract": lambda: run_extraction_for_pending(use_llm=use_llm),
        "export": (lambda: export_validated_snapshot(export_dir)) if export_dir is not None else None,
    }
    if step_fns:
        fns.update(step_fns)

    state = (load_state(run_id, state_dir) if resume else None) or RunState(
        run_id=run_id, started_at=datetime.now(timezone.utc).isoformat()
    )

    for name in STEP_ORDER:
        fn = fns.get(name)
        if fn is None:
            state.steps[name] = StepResult(name=name, status=StepStatus.SKIPPED, detail={"reason": "not configured for this run"})
            _save_state(state, state_dir)
            continue

        if resume and state.succeeded(name):
            state.steps[name] = StepResult(name=name, status=StepStatus.SKIPPED, detail=state.steps[name].detail)
            _save_state(state, state_dir)
            continue

        state.steps[name] = StepResult(name=name, status=StepStatus.RUNNING)
        _save_state(state, state_dir)
        try:
            detail = fn()
            state.steps[name] = StepResult(name=name, status=StepStatus.SUCCESS, detail=detail)
            _save_state(state, state_dir)
        except Exception as exc:  # noqa: BLE001 -- must record the failure, not crash the runner silently
            state.steps[name] = StepResult(name=name, status=StepStatus.FAILED, error=str(exc)[:2000])
            state.finished_at = datetime.now(timezone.utc).isoformat()
            _save_state(state, state_dir)
            return state  # stop here -- never run/publish a later step against an incomplete result

    state.finished_at = datetime.now(timezone.utc).isoformat()
    _save_state(state, state_dir)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--raw-jsonl", type=Path, default=None)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    state = run_pipeline(
        run_id=args.run_id,
        raw_jsonl=args.raw_jsonl,
        export_dir=args.export_dir,
        use_llm=not args.no_llm,
        resume=args.resume,
    )
    print(json.dumps(state.as_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
