"""One-shot guard for the external test.

The external TCGA evaluation may be run once. The first run writes a record (sha256 of the external
test manifest and of the model bundle, timestamp). Later runs refuse unless force=True, and every
forced re-run is appended to the record's history so it is visible that the test set was reused.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class ExternalTestAlreadyRun(RuntimeError):
    pass


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_sha256(df) -> str:
    """sha256 of a DataFrame serialised as CSV with sorted rows/columns (stable across runs)."""
    canon = df.sort_values("subject_id")[sorted(df.columns)].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def claim_external_run(record_path: str | Path, manifest_sha256: str, bundle_sha256: str | None = None,
                       force: bool = False) -> dict:
    """Write/append the run record; raise ExternalTestAlreadyRun if a record exists and not force.

    manifest_sha256 should be frame_sha256(external test rows) or sha256_of(manifest file)."""
    record_path = Path(record_path)
    entry = {"run_at": datetime.now(timezone.utc).isoformat(), "manifest_sha256": manifest_sha256,
             "bundle_sha256": bundle_sha256, "forced": bool(force)}
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if not force:
            raise ExternalTestAlreadyRun(
                f"external test already run at {record['history'][0]['run_at']} (record {record_path}); "
                "re-running tunes on the test set. Use --force only if you will report the re-run."
            )
        record["history"].append(entry)
    else:
        record = {"history": [entry]}
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2))
    return entry
