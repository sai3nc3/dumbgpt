"""Acceptance and regression tests for safety, provenance, and AST integrity."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minigpt.safety import (  # noqa: E402
    SafetyCheckError,
    TINYSHAKESPEARE_BYTES,
    TINYSHAKESPEARE_SHA256,
    normalize_package_name,
    scan_project_source_ast,
    scan_text_safety,
    verify_dataset_file,
    verify_requirements_file,
)


class TestSafetyAndProvenance(unittest.TestCase):
    """Verify package pins/hashes, dataset integrity, payload checks, and AST audit."""

    def test_pep503_package_name_normalization(self) -> None:
        self.assertEqual(normalize_package_name("typing_extensions"), "typing-extensions")
        self.assertEqual(normalize_package_name("MarkupSafe"), "markupsafe")
        self.assertEqual(normalize_package_name("Torch.__Test"), "torch-test")

    def test_requirements_file_verified_against_active_venv(self) -> None:
        req_path = PROJECT_ROOT / "requirements.txt"
        result = verify_requirements_file(req_path)
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["package_count"], 10)
        self.assertEqual(result["unexpected_packages"], [])

        names = {pkg["normalized_name"] for pkg in result["packages"]}
        self.assertIn("torch", names)
        self.assertIn("numpy", names)
        self.assertIn("typing-extensions", names)
        self.assertIn("markupsafe", names)

    def test_requirements_rejects_unpinned_or_missing_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            unpinned = tmp_dir / "unpinned.txt"
            unpinned.write_text("torch>=2.8.0 --hash=sha256:" + "a" * 64 + "\n", encoding="utf-8")
            with self.assertRaises(SafetyCheckError):
                verify_requirements_file(unpinned)

            missing_hash = tmp_dir / "missing_hash.txt"
            missing_hash.write_text("torch==2.8.0\n", encoding="utf-8")
            with self.assertRaises(SafetyCheckError):
                verify_requirements_file(missing_hash)

    def test_tinyshakespeare_dataset_sha256_and_safety(self) -> None:
        data_path = PROJECT_ROOT / "data" / "tinyshakespeare.txt"
        result = verify_dataset_file(
            data_path,
            expected_sha256=TINYSHAKESPEARE_SHA256,
            expected_bytes=TINYSHAKESPEARE_BYTES,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["sha256"], TINYSHAKESPEARE_SHA256)
        self.assertEqual(result["byte_count"], TINYSHAKESPEARE_BYTES)

        with self.assertRaises(SafetyCheckError):
            verify_dataset_file(data_path, expected_sha256="0" * 64)

    def test_scan_text_safety_rejects_malicious_payloads(self) -> None:
        clean = b"ROMEO:\nO, she doth teach the torches to burn bright!\n"
        res = scan_text_safety(clean, strict_ascii_corpus=True)
        self.assertTrue(res["ok"])

        unsafe_payloads = [
            b"hello\x00world",
            b"\xff\xfe\xfd",
            "hello \u202e world".encode("utf-8"),  # Trojan-Source RLO
            "hello \u2066 world".encode("utf-8"),  # Trojan-Source LRI
            b"<script>alert(1)</script>",
            b"<!DOCTYPE html><html></html>",
            b"#!/bin/sh\nrm -rf /",
            b"eval('1+1')",
            b"exec('import os')",
            b"os.system('id')",
        ]
        for payload in unsafe_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(SafetyCheckError):
                    scan_text_safety(payload, strict_ascii_corpus=True)

    def test_safety_modules_import_only_stdlib(self) -> None:
        targets = [
            PROJECT_ROOT / "minigpt" / "safety.py",
            PROJECT_ROOT / "scripts" / "safety_check.py",
        ]
        for path in targets:
            with self.subTest(path=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                imported_roots: set[str] = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            imported_roots.add(alias.name.split(".")[0])
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imported_roots.add(node.module.split(".")[0])

                for mod_name in sorted(imported_roots):
                    if mod_name == "minigpt" and path.name == "safety_check.py":
                        continue
                    self.assertNotIn(mod_name, {"torch", "numpy", "sympy", "jinja2", "networkx"})
                    spec = importlib.util.find_spec(mod_name)
                    self.assertIsNotNone(spec, f"Cannot resolve import {mod_name!r}")
                    origin = getattr(spec, "origin", None) or ""
                    self.assertNotIn(
                        "site-packages",
                        origin,
                        f"{path.name} must stay stdlib-only; found third-party import {mod_name!r}",
                    )

    def test_project_source_ast_scan_and_appledouble_ignore(self) -> None:
        res = scan_project_source_ast(PROJECT_ROOT, require_server=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["violations"], 0)
        self.assertGreaterEqual(res["files_scanned"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "minigpt").mkdir()
            (root / "scripts").mkdir()
            (root / "minigpt" / "clean.py").write_text("x = 1 + 2\n", encoding="utf-8")
            # AppleDouble file with invalid content must be ignored.
            (root / "minigpt" / "._clean.py").write_bytes(b"\x00\x05\x16\x07evil")
            (root / "scripts" / "ok.py").write_text("print('ok')\n", encoding="utf-8")

            ok_res = scan_project_source_ast(root, require_server=False)
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["files_scanned"], 2)

            # Forbidden call should fail.
            (root / "scripts" / "bad_eval.py").write_text("eval('1+1')\n", encoding="utf-8")
            with self.assertRaises(SafetyCheckError):
                scan_project_source_ast(root, require_server=False)
            (root / "scripts" / "bad_eval.py").unlink()

            # Forbidden parent repo reference should fail.
            (root / "scripts" / "bad_ref.py").write_text("p = '../engine/model.py'\n", encoding="utf-8")
            with self.assertRaises(SafetyCheckError):
                scan_project_source_ast(root, require_server=False)

    def test_safety_check_report_exists_and_passes(self) -> None:
        report_path = PROJECT_ROOT / "SAFETY_CHECK.md"
        self.assertTrue(report_path.is_file(), "SAFETY_CHECK.md must exist")
        content = report_path.read_text(encoding="utf-8")
        self.assertIn("PASS", content)
        self.assertIn(TINYSHAKESPEARE_SHA256, content)


if __name__ == "__main__":
    unittest.main()
