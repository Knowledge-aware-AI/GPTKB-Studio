"""Rewrites the HTML report of a run that is not going, with the current report code.

The server calls it after a run was stopped or died (such a run does not write
its final report), so that its entity pages say why an entity was not explored:

    python -m app.disambig.rewrite <run dir>

Only the run's html/ folder changes. If the run is resumed while the rewrite is
going (its settings file changes its start or end), the rewrite stops and exits
with code 3, leaving the pages to the running run.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from app.disambig import store as S
from app.disambig.report import ReportWriter
from app.disambig.runner import DisambigConfig, DisambiguatedKBCRunner, LLMClient


def _session(run_dir: Path) -> tuple:
    try:
        config = json.loads((run_dir / "runConfig.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (None,)
    return config.get("resumed_at"), config.get("started_at"), config.get("ended_at"), config.get("end_reason")


def rewrite(run_dir: Path) -> bool:
    """True if the report was rewritten completely (or there is nothing to rewrite)."""
    if not (run_dir / "knowledgeBase.db").exists():
        return True  # the run never got going: no knowledge base, no report pages
    data = json.loads((run_dir / "runConfig.json").read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(DisambigConfig)}
    config = DisambigConfig(**{k: v for k, v in data.items() if k in fields})
    # A rewrite contacts no model endpoint (whatever URL the run was given): the
    # run's reasoning settings and its cost so far come from its database.
    probe = LLMClient._capability
    LLMClient._capability = lambda self, role: None
    try:
        runner = DisambiguatedKBCRunner(config=config, run_dir=run_dir, emit=lambda event: None,
                                        pause_event=threading.Event(), stop_event=threading.Event())
    finally:
        LLMClient._capability = probe
    runner.db = S.connect(runner.db_path)
    try:
        runner.cost_before_session = float(S.get_meta(runner.db, "cost_usd", "0") or 0)
        row = runner.db.execute("SELECT reasoning_effort, reasoning_enabled FROM run").fetchone()
        if row:
            used = (row[0], None if row[1] is None else bool(row[1]))
            runner.llm.resolved_reasoning = lambda role, used=used: used if role == "elicitation" else (None, None)
        # "Runtime (this session)": the run's last session, from its saved times.
        begin = data.get("resumed_at") or data.get("started_at")
        if begin and data.get("ended_at"):
            seconds = (datetime.fromisoformat(data["ended_at"]) - datetime.fromisoformat(begin)).total_seconds()
            runner.started_at = time.monotonic() - seconds
        session = _session(run_dir)
        runner.report = ReportWriter(runner)
        return runner.report.write(full=True, final=True, keep_going=lambda: _session(run_dir) == session)
    finally:
        runner.db.close()


if __name__ == "__main__":
    complete = all([rewrite(Path(arg)) for arg in sys.argv[1:]])
    sys.exit(0 if complete else 3)
