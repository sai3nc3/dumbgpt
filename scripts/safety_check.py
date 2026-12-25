#!/usr/bin/env python3
"""CLI entrypoint for safety, provenance, and AST integrity verification.

This script imports ONLY Python standard library modules (plus minigpt.safety,
which is itself strictly stdlib-only) so it can audit the project before any
ML dependencies or training code are executed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.safety import (  # noqa: E402
    SafetyCheckError,
    TINYSHAKESPEARE_BYTES,
    TINYSHAKESPEARE_SHA256,
    TINYSHAKESPEARE_URL,
    fetch_and_verify_dataset,
    scan_project_source_ast,
    verify_dataset_file,
    verify_requirements_file,
    write_safety_report,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for the safety audit."""
    parser = argparse.ArgumentParser(
        description="Verify package pins/hashes, dataset provenance/safety, and project AST."
    )
    parser.add_argument(
        "--fetch-data",
        action="store_true",
        help="Download TinyShakespeare over HTTPS and verify SHA-256 and text safety.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify requirements.txt, local dataset file, and project Python AST.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write verification summary to SAFETY_CHECK.md.",
    )
    parser.add_argument(
        "--require-server",
        action="store_true",
        help="Require server.py to exist and pass the AST safety scan.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON summary to stdout.",
    )
    return parser.parse_args(argv)


def run_safety_checks(
    root_dir: Path,
    fetch_data: bool = False,
    write_report: bool = False,
    require_server: bool = False,
) -> Dict[str, Any]:
    """Execute package, dataset, and AST safety checks and optionally write report."""
    req_path = root_dir / "requirements.txt"
    data_path = root_dir / "data" / "tinyshakespeare.txt"
    report_path = root_dir / "SAFETY_CHECK.md"

    req_result = verify_requirements_file(req_path)

    if fetch_data:
        dataset_result = fetch_and_verify_dataset(
            url=TINYSHAKESPEARE_URL,
            dest_path=data_path,
            expected_sha256=TINYSHAKESPEARE_SHA256,
            expected_bytes=TINYSHAKESPEARE_BYTES,
        )
    else:
        dataset_result = verify_dataset_file(
            path=data_path,
            expected_sha256=TINYSHAKESPEARE_SHA256,
            expected_bytes=TINYSHAKESPEARE_BYTES,
        )
        dataset_result.setdefault("url", TINYSHAKESPEARE_URL)

    ast_result = scan_project_source_ast(
        root_dir=root_dir,
        require_server=require_server,
    )

    results: Dict[str, Any] = {
        "ok": True,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requirements": req_result,
        "dataset": dataset_result,
        "ast_scan": ast_result,
    }

    if write_report:
        write_safety_report(report_path, results)
        results["report_path"] = str(report_path)

    return results


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint returning 0 on success and 1 on any safety violation."""
    args = parse_args(argv)
    try:
        results = run_safety_checks(
            root_dir=PROJECT_ROOT,
            fetch_data=args.fetch_data,
            write_report=args.write_report,
            require_server=args.require_server,
        )
    except SafetyCheckError as exc:
        print(f"[SAFETY CHECK FAILED] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        req = results["requirements"]
        ds = results["dataset"]
        ast_scan = results["ast_scan"]
        print(
            "[SAFETY CHECK PASSED] "
            f"packages={req['package_count']} "
            f"dataset_bytes={ds['byte_count']} "
            f"sha256={ds['sha256'][:16]}... "
            f"ast_files={ast_scan['files_scanned']}"
        )
        if "report_path" in results:
            print(f"Wrote safety report: {results['report_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
