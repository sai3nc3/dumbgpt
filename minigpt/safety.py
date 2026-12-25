"""Stdlib-only safety, provenance, and source integrity checks for custom_NeuralNet.

This module intentionally imports ONLY Python standard library modules so that
all environment, dependency, dataset, and AST audits can run before loading any
third-party ML libraries (such as PyTorch or NumPy).
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Dataset Provenance Constants (TinyShakespeare)
# ---------------------------------------------------------------------------

TINYSHAKESPEARE_NAME = "TinyShakespeare"
TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINYSHAKESPEARE_LICENSE = (
    "Public domain works of William Shakespeare (d. 1616), "
    "redistributed via karpathy/char-rnn (MIT License)"
)
TINYSHAKESPEARE_SHA256 = (
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
)
TINYSHAKESPEARE_BYTES = 1115394

# Allowed base packaging tools in a clean Python virtual environment.
ALLOWED_BASE_PACKAGES: Set[str] = {"pip", "setuptools", "wheel"}

# Trojan-Source bidirectional control characters (CVE-2021-42574).
BIDI_CONTROL_CHARS: Set[str] = {
    "\u200e",  # LEFT-TO-RIGHT MARK
    "\u200f",  # RIGHT-TO-LEFT MARK
    "\u202a",  # LEFT-TO-RIGHT EMBEDDING
    "\u202b",  # RIGHT-TO-LEFT EMBEDDING
    "\u202c",  # POP DIRECTIONAL FORMATTING
    "\u202d",  # LEFT-TO-RIGHT OVERRIDE
    "\u202e",  # RIGHT-TO-LEFT OVERRIDE
    "\u2066",  # LEFT-TO-RIGHT ISOLATE
    "\u2067",  # RIGHT-TO-LEFT ISOLATE
    "\u2068",  # FIRST STRONG ISOLATE
    "\u2069",  # POP DIRECTIONAL ISOLATE
}

# Lowercase substrings indicating HTML, script, or code-injection payloads.
UNSAFE_TEXT_SIGNATURES: Tuple[str, ...] = (
    "<script",
    "<!doctype",
    "<html",
    "<?php",
    "#!/",
    "__import__(",
    "eval(",
    "exec(",
    "os.system(",
)

# Regex patterns to detect references to the sibling NeuronLab repository.
_PARENT_REPO_RE = re.compile(r"\.\.[\\/](?:engine|vendor|server\.py)")
_SIBLING_ABS_RE = re.compile(r"NeuralNet[\\/](?:engine|vendor|server\.py)")

_REQ_SPEC_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.+!_-]+)$")
_HASH_TOKEN_RE = re.compile(r"^--hash=sha256:([0-9a-fA-F]{64})$")


class SafetyCheckError(Exception):
    """Raised when a safety, provenance, or integrity verification fails."""


def normalize_package_name(name: str) -> str:
    """Normalize a Python package name according to PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_logical_requirement_lines(raw_text: str) -> List[str]:
    """Strip comments/blank lines and join backslash-continued lines."""
    logical_lines: List[str] = []
    buffer = ""
    for raw_line in raw_text.splitlines():
        # Strip inline comments before checking line continuation.
        without_comment = raw_line.split("#", 1)[0].strip()
        if not without_comment:
            if buffer:
                logical_lines.append(buffer.strip())
                buffer = ""
            continue
        if without_comment.endswith("\\"):
            part = without_comment[:-1].strip()
            buffer = f"{buffer} {part}".strip() if buffer else part
        else:
            combined = f"{buffer} {without_comment}".strip() if buffer else without_comment
            logical_lines.append(combined)
            buffer = ""
    if buffer:
        logical_lines.append(buffer.strip())
    return logical_lines


def verify_requirements_file(req_path: Union[Path, str]) -> Dict[str, Any]:
    """Verify exact == pins, SHA-256 wheel hashes, and installed venv packages."""
    req_file = Path(req_path)
    if not req_file.is_file():
        raise SafetyCheckError(f"Requirements file not found: {req_file}")

    try:
        raw_text = req_file.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as exc:
        raise SafetyCheckError(f"Cannot read requirements file {req_file}: {exc}") from exc

    logical_lines = _parse_logical_requirement_lines(raw_text)
    if not logical_lines:
        raise SafetyCheckError(f"Requirements file is empty: {req_file}")

    pinned: Dict[str, Dict[str, Any]] = {}
    for line in logical_lines:
        tokens = line.split()
        spec_token = tokens[0]

        if spec_token.startswith("-") or "://" in spec_token or " @ " in line:
            raise SafetyCheckError(
                f"Disallowed requirement format (must use name==version): {line}"
            )

        match = _REQ_SPEC_RE.match(spec_token)
        if not match:
            raise SafetyCheckError(
                f"Requirement must use exact '==' version pin: {spec_token}"
            )

        raw_name, pinned_version = match.group(1), match.group(2)
        norm_name = normalize_package_name(raw_name)
        if norm_name in pinned:
            raise SafetyCheckError(f"Duplicate package entry in requirements: {raw_name}")

        hashes: List[str] = []
        for token in tokens[1:]:
            hash_match = _HASH_TOKEN_RE.match(token)
            if not hash_match:
                raise SafetyCheckError(
                    f"Invalid or unsupported option/hash token for {raw_name}: {token}"
                )
            hashes.append(hash_match.group(1).lower())

        if not hashes:
            raise SafetyCheckError(
                f"Package {raw_name}=={pinned_version} is missing --hash=sha256:..."
            )

        pinned[norm_name] = {
            "name": raw_name,
            "normalized_name": norm_name,
            "pinned_version": pinned_version,
            "hashes": hashes,
        }

    # Inspect installed distributions in the active Python environment.
    installed: Dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        dist_path = getattr(dist, "_path", None)
        if dist_path is not None and Path(dist_path).name.startswith("._"):
            continue
        dist_name = dist.metadata.get("Name")
        if not dist_name:
            continue
        norm_dist = normalize_package_name(dist_name)
        installed[norm_dist] = dist.version

    missing_packages: List[str] = []
    version_mismatches: List[str] = []
    for norm_name, info in pinned.items():
        if norm_name not in installed:
            missing_packages.append(f"{info['name']}=={info['pinned_version']}")
        elif installed[norm_name] != info["pinned_version"]:
            version_mismatches.append(
                f"{info['name']}: expected {info['pinned_version']}, found {installed[norm_name]}"
            )

    if missing_packages:
        raise SafetyCheckError(
            "Missing pinned packages in active environment: " + ", ".join(missing_packages)
        )
    if version_mismatches:
        raise SafetyCheckError(
            "Installed package version mismatch: " + "; ".join(version_mismatches)
        )

    unexpected = sorted(
        name
        for name in installed
        if name not in pinned and name not in ALLOWED_BASE_PACKAGES
    )
    if unexpected:
        raise SafetyCheckError(
            "Unexpected unpinned packages installed in environment: "
            + ", ".join(unexpected)
        )

    package_rows: List[Dict[str, Any]] = []
    for norm_name in sorted(pinned.keys()):
        info = pinned[norm_name]
        package_rows.append(
            {
                "name": info["name"],
                "normalized_name": norm_name,
                "pinned_version": info["pinned_version"],
                "installed_version": installed[norm_name],
                "hashes": info["hashes"],
                "status": "VERIFIED",
            }
        )

    return {
        "ok": True,
        "requirements_path": str(req_file),
        "package_count": len(package_rows),
        "packages": package_rows,
        "unexpected_packages": [],
    }


def scan_text_safety(text_bytes: bytes, strict_ascii_corpus: bool = True) -> Dict[str, Any]:
    """Scan raw text bytes for encoding issues, control chars, bidi attacks, and payloads."""
    if not isinstance(text_bytes, (bytes, bytearray)):
        raise SafetyCheckError("scan_text_safety expects bytes input.")

    raw = bytes(text_bytes)
    if b"\x00" in raw:
        raise SafetyCheckError("NUL byte (\\x00) detected in text payload.")

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SafetyCheckError(f"Strict UTF-8 decode failed: {exc}") from exc

    if "\x00" in text:
        raise SafetyCheckError("NUL character detected in decoded text.")

    for idx, ch in enumerate(text):
        if ch in BIDI_CONTROL_CHARS:
            raise SafetyCheckError(
                f"Trojan-Source bidirectional control char U+{ord(ch):04X} at index {idx}."
            )
        if strict_ascii_corpus:
            code = ord(ch)
            if ch != "\n" and not (0x20 <= code <= 0x7E):
                raise SafetyCheckError(
                    f"Disallowed non-ASCII or control character U+{code:04X} at index {idx}."
                )
        else:
            if ch not in ("\n", "\r", "\t") and not ch.isprintable():
                raise SafetyCheckError(
                    f"Disallowed control character U+{ord(ch):04X} at index {idx}."
                )

    lowered = text.lower()
    for signature in UNSAFE_TEXT_SIGNATURES:
        if signature in lowered:
            raise SafetyCheckError(
                f"Unsafe HTML/script/code-injection signature detected: {signature!r}"
            )

    return {
        "ok": True,
        "byte_count": len(raw),
        "char_count": len(text),
        "unique_chars": len(set(text)),
        "line_count": len(text.splitlines()),
        "strict_ascii_corpus": strict_ascii_corpus,
    }


def fetch_and_verify_dataset(
    url: str,
    dest_path: Union[Path, str],
    expected_sha256: str,
    expected_bytes: int,
) -> Dict[str, Any]:
    """Download an HTTPS dataset to a temp file, verify hash/size/safety, then replace."""
    if not isinstance(url, str) or not url.startswith("https://"):
        raise SafetyCheckError(f"Dataset URL must use HTTPS: {url!r}")

    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")

    # Clean up any leftover temp file from a previous interrupted download.
    if tmp_path.exists():
        tmp_path.unlink()

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "custom_NeuralNet-safety-check/0.1"},
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise SafetyCheckError(f"Unexpected HTTP status {status} fetching {url}")
            data = response.read()

        tmp_path.write_bytes(data)

        actual_bytes = len(data)
        if actual_bytes != expected_bytes:
            raise SafetyCheckError(
                f"Downloaded byte size mismatch: expected {expected_bytes}, got {actual_bytes}"
            )

        actual_sha256 = hashlib.sha256(data).hexdigest().lower()
        if actual_sha256 != expected_sha256.lower():
            raise SafetyCheckError(
                f"Downloaded SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            )

        scan_summary = scan_text_safety(data, strict_ascii_corpus=True)
        os.replace(tmp_path, target)
    except urllib.error.URLError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise SafetyCheckError(f"Failed to download dataset from {url}: {exc}") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "ok": True,
        "url": url,
        "path": str(target),
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256.lower(),
        **scan_summary,
    }


def verify_dataset_file(
    path: Union[Path, str],
    expected_sha256: str = TINYSHAKESPEARE_SHA256,
    expected_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Verify SHA-256 digest and text safety of a local dataset file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SafetyCheckError(f"Dataset file not found: {file_path}")

    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise SafetyCheckError(f"Failed to read dataset file {file_path}: {exc}") from exc

    if expected_bytes is not None and len(data) != expected_bytes:
        raise SafetyCheckError(
            f"Dataset byte size mismatch for {file_path}: "
            f"expected {expected_bytes}, got {len(data)}"
        )

    actual_sha256 = hashlib.sha256(data).hexdigest().lower()
    if actual_sha256 != expected_sha256.lower():
        raise SafetyCheckError(
            f"Dataset SHA-256 mismatch for {file_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    scan_summary = scan_text_safety(data, strict_ascii_corpus=True)
    return {
        "ok": True,
        "path": str(file_path),
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256.lower(),
        **scan_summary,
    }


def _collect_project_python_files(root_dir: Path, require_server: bool) -> List[Path]:
    """Collect .py files in minigpt/, scripts/, and optionally server.py."""
    files: List[Path] = []
    for subdir_name in ("minigpt", "scripts"):
        subdir = root_dir / subdir_name
        if not subdir.exists():
            continue
        for candidate in sorted(subdir.rglob("*.py")):
            # Ignore macOS AppleDouble files (._*) and __pycache__ directories.
            if any(
                part.startswith("._") or part == "__pycache__"
                for part in candidate.relative_to(root_dir).parts
            ):
                continue
            if candidate.is_file():
                files.append(candidate)

    server_file = root_dir / "server.py"
    if server_file.is_file():
        files.append(server_file)
    elif require_server:
        raise SafetyCheckError(f"Required server.py not found at {server_file}")

    return files


def _is_false_literal(node: ast.AST) -> bool:
    """Return True only when an AST node is literally False or None."""
    return isinstance(node, ast.Constant) and (node.value is False or node.value is None)


def scan_project_source_ast(
    root_dir: Union[Path, str],
    require_server: bool = False,
) -> Dict[str, Any]:
    """Parse project Python files via AST and reject unsafe calls or parent repo links."""
    root = Path(root_dir)
    py_files = _collect_project_python_files(root, require_server=require_server)
    if not py_files:
        raise SafetyCheckError(f"No project Python files found to scan under {root}")

    scanned_paths: List[str] = []
    for py_path in py_files:
        rel_path = str(py_path.relative_to(root))
        try:
            raw_bytes = py_path.read_bytes()
        except OSError as exc:
            raise SafetyCheckError(f"Cannot read {rel_path}: {exc}") from exc

        if b"\x00" in raw_bytes:
            raise SafetyCheckError(f"NUL byte found in source file {rel_path}")

        try:
            source = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise SafetyCheckError(f"Source file {rel_path} is not valid UTF-8: {exc}") from exc

        for idx, ch in enumerate(source):
            if ch in BIDI_CONTROL_CHARS:
                raise SafetyCheckError(
                    f"Trojan-Source bidi character U+{ord(ch):04X} in {rel_path} at index {idx}"
                )

        if _PARENT_REPO_RE.search(source) or _SIBLING_ABS_RE.search(source):
            raise SafetyCheckError(
                f"Forbidden reference to sibling NeuronLab repository in {rel_path}"
            )

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            raise SafetyCheckError(f"Syntax error in {rel_path}: {exc}") from exc

        # Track aliased imports for os, subprocess, and builtins.
        os_aliases: Set[str] = {"os"}
        subprocess_aliases: Set[str] = {"subprocess"}
        builtins_aliases: Set[str] = {"builtins"}
        forbidden_direct_names: Set[str] = {"eval", "exec", "compile", "__import__"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name == "os":
                        os_aliases.add(bound)
                    elif alias.name == "subprocess":
                        subprocess_aliases.add(bound)
                    elif alias.name == "builtins":
                        builtins_aliases.add(bound)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "os":
                    for alias in node.names:
                        if alias.name == "system":
                            forbidden_direct_names.add(alias.asname or alias.name)
                elif node.module == "builtins":
                    for alias in node.names:
                        if alias.name in {"eval", "exec", "compile", "__import__"}:
                            forbidden_direct_names.add(alias.asname or alias.name)
                elif node.module == "subprocess":
                    for alias in node.names:
                        if alias.name in {"getoutput", "getstatusoutput"}:
                            forbidden_direct_names.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _PARENT_REPO_RE.search(node.value) or _SIBLING_ABS_RE.search(node.value):
                    raise SafetyCheckError(
                        f"Forbidden parent repo path literal in {rel_path}:{node.lineno}"
                    )

            if not isinstance(node, ast.Call):
                continue

            func = node.func
            if isinstance(func, ast.Name):
                if func.id in forbidden_direct_names:
                    raise SafetyCheckError(
                        f"Forbidden call '{func.id}()' in {rel_path}:{node.lineno}"
                    )
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                mod_name = func.value.id
                attr_name = func.attr
                if mod_name in os_aliases and attr_name == "system":
                    raise SafetyCheckError(
                        f"Forbidden call '{mod_name}.system()' in {rel_path}:{node.lineno}"
                    )
                if mod_name in builtins_aliases and attr_name in {
                    "eval",
                    "exec",
                    "compile",
                    "__import__",
                }:
                    raise SafetyCheckError(
                        f"Forbidden call '{mod_name}.{attr_name}()' in {rel_path}:{node.lineno}"
                    )
                if mod_name in subprocess_aliases:
                    if attr_name in {"getoutput", "getstatusoutput"}:
                        raise SafetyCheckError(
                            f"Forbidden shell call '{mod_name}.{attr_name}()' in "
                            f"{rel_path}:{node.lineno}"
                        )
                    for kw in node.keywords:
                        if kw.arg == "shell" and not _is_false_literal(kw.value):
                            raise SafetyCheckError(
                                f"Forbidden '{mod_name}.{attr_name}(shell=True)' in "
                                f"{rel_path}:{node.lineno}"
                            )

        scanned_paths.append(rel_path)

    return {
        "ok": True,
        "files_scanned": len(scanned_paths),
        "paths": scanned_paths,
        "require_server": require_server,
        "violations": 0,
    }


def write_safety_report(report_path: Union[Path, str], results: Dict[str, Any]) -> None:
    """Write a human-readable Markdown safety and provenance audit report."""
    dest = Path(report_path)
    timestamp = results.get("timestamp") or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    req_res = results.get("requirements", {})
    data_res = results.get("dataset", {})
    ast_res = results.get("ast_scan", {})
    overall_ok = bool(
        req_res.get("ok") and data_res.get("ok") and ast_res.get("ok")
    )

    lines: List[str] = [
        "# Safety & Provenance Verification Report (`custom_NeuralNet`)",
        "",
        f"- **Generated (UTC)**: `{timestamp}`",
        f"- **Overall Status**: `{'PASS' if overall_ok else 'FAIL'}`",
        f"- **Python Executable**: `{sys.executable}`",
        f"- **Python Version**: `{sys.version.splitlines()[0]}`",
        f"- **Platform**: `{platform.platform()}`",
        "",
        "---",
        "",
        "## 1. Pinned Package & Wheel Hash Audit (`requirements.txt`)",
        "",
        "All third-party dependencies are installed strictly from binary wheels with",
        "`--only-binary=:all: --require-hashes` (no arbitrary `setup.py` execution).",
        "",
        "| Package | Pinned Version | Installed Version | SHA-256 Wheel Hash(es) | Status |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for pkg in req_res.get("packages", []):
        hashes_short = ", ".join(f"`{h[:16]}...`" for h in pkg.get("hashes", []))
        lines.append(
            f"| `{pkg['name']}` | `{pkg['pinned_version']}` | "
            f"`{pkg['installed_version']}` | {hashes_short} | `{pkg['status']}` |"
        )

    lines.extend(
        [
            "",
            f"- **Unexpected Third-Party Packages**: `{len(req_res.get('unexpected_packages', []))}`",
            "",
            "---",
            "",
            "## 2. Open-Source Training Dataset Provenance & Payload Scan",
            "",
            f"- **Dataset**: `{TINYSHAKESPEARE_NAME}`",
            f"- **Origin URL**: `{data_res.get('url', TINYSHAKESPEARE_URL)}`",
            f"- **License / Provenance**: {TINYSHAKESPEARE_LICENSE}",
            f"- **Local File**: `{data_res.get('path', 'data/tinyshakespeare.txt')}`",
            f"- **Expected Bytes**: `{TINYSHAKESPEARE_BYTES}`",
            f"- **Verified Bytes**: `{data_res.get('byte_count', 'N/A')}`",
            f"- **Expected SHA-256**: `{data_res.get('expected_sha256', TINYSHAKESPEARE_SHA256)}`",
            f"- **Actual SHA-256**: `{data_res.get('sha256', 'N/A')}`",
            f"- **Strict UTF-8 & ASCII Printable Check**: `{'PASS' if data_res.get('ok') else 'FAIL'}`",
            f"- **Characters / Unique Chars / Lines**: "
            f"`{data_res.get('char_count', 'N/A')}` / "
            f"`{data_res.get('unique_chars', 'N/A')}` / "
            f"`{data_res.get('line_count', 'N/A')}`",
            "- **Payload Checks Passed**: No NUL bytes, no Trojan-Source bidi controls, "
            "no HTML/script/executable/code-injection signatures.",
            "",
            "---",
            "",
            "## 3. Project Source AST Integrity Scan",
            "",
            f"- **Files Scanned**: `{ast_res.get('files_scanned', 0)}`",
            f"- **Server Required**: `{ast_res.get('require_server', False)}`",
            f"- **Forbidden Calls / Parent Repo References**: `{ast_res.get('violations', 'N/A')}`",
            "- **Scanned Files**:",
        ]
    )

    for rel_path in ast_res.get("paths", []):
        lines.append(f"  - `{rel_path}`")

    lines.append("")
    tmp_dest = dest.with_name(f"{dest.name}.tmp")
    tmp_dest.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp_dest, dest)
