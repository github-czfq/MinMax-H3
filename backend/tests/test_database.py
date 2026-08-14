from __future__ import annotations

import json

from h3studio_backend.database import Database
from h3studio_backend.schemas import GenerationRequest, JobStatus


def test_wal_and_interrupted_recovery(tmp_path):
    database = Database(tmp_path / "state.sqlite3")
    assert database.initialize() == 0
    request = GenerationRequest(mode="t2v", prompt="test")
    job = database.create_job(request)
    database.update_job_fields(job["id"], status=JobStatus.RUNNING.value, stage="sampling")

    recovered = Database(database.path)
    assert recovered.initialize() == 1
    restored = recovered.get_job(job["id"])
    assert restored["status"] == "interrupted"
    assert restored["error"]["code"] == "process_interrupted"
    assert recovered.diagnostics()["journal_mode"] == "wal"

