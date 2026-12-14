#!/usr/bin/env python3
"""Audit a public staging tree against a reviewed, exact JSON file allowlist.

Does not publish, modify staging files, or print credential matches. Reports only
rule names and locations. Pass an output path outside the staging tree.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

TEXT_EXTENSIONS = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".tex", ".bib", ".bst", ".sty", ".sh", ".csv", ".tsv", ".html", ".css", ".js", ".svg"}
SPECIAL_FILES = {".gitignore", ".gitattributes", "LICENSE", "NOTICE", "Makefile"}
FORBIDDEN_PARTS = {".git", ".ssh", ".aws", ".config", ".venv", "venv", "__pycache__", "node_modules", "cache", "caches", "models", "datasets", "videos"}
FORBIDDEN_NAMES = {".env", ".netrc", ".npmrc", ".pypirc", "credentials", "credentials.json", "secrets.json", "id_rsa", "id_ed25519", ".DS_Store"}
FORBIDDEN_EXTENSIONS = {".pyc", ".pyo", ".pt", ".pth", ".bin", ".safetensors", ".mp4", ".avi", ".mov", ".parquet", ".jsonl", ".log", ".key", ".pem"}
CREDENTIAL_RULES = {
    "huggingface_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "github_classic_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "github_fine_grained_token": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "private_key_header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    "openai_api_key": re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "url_embedded_credentials": re.compile(r"https?://[^\s/:@]+:[^\s/@]{4,}@"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def audit(root: Path, manifest: dict) -> dict:
    errors: list[dict] = []
    inventory: list[dict] = []

    def fail(path: str, rule: str, line: int | None = None) -> None:
        entry = {"path": path, "rule": rule, "match": "[REDACTED]"}
        if line is not None:
            entry["line"] = line
        errors.append(entry)

    expected = {}
    for entry in manifest.get("files", []):
        if not isinstance(entry, dict) or not all(k in entry for k in ("path", "sha256", "size_bytes")):
            raise ValueError("Every allowlist entry needs path, sha256, and size_bytes")
        rel = entry["path"]
        pp = PurePosixPath(rel)
        if pp.is_absolute() or ".." in pp.parts or "\\" in rel or rel != pp.as_posix():
            raise ValueError("Invalid allowlist relative path")
        if rel in expected:
            raise ValueError("Duplicate allowlist entry")
        expected[rel] = entry
    if not expected:
        raise ValueError("Empty allowlist")

    def check_path(rel: str) -> None:
        p = PurePosixPath(rel)
        if p.is_absolute() or ".." in p.parts or "\\" in rel:
            fail(rel, "unsafe_relative_path")
        if any(part.lower() in FORBIDDEN_PARTS for part in p.parts):
            fail(rel, "private_or_bulk_directory")
        if p.name in FORBIDDEN_NAMES or p.name.startswith(".env."):
            fail(rel, "private_basename")
        if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
            fail(rel, "private_or_bulk_extension")
        if p.name.endswith(("_status.json", "_pid.json", "_launch.json")) or p.name == "supervisor_status.json":
            fail(rel, "live_operational_record")

    def scan_text(rel: str, text: str) -> None:
        for rule, pattern in CREDENTIAL_RULES.items():
            for match in pattern.finditer(text):
                fail(rel, rule, text.count("\n", 0, match.start()) + 1)
        if PurePosixPath(rel).suffix.lower() == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                fail(rel, "invalid_json")
                return

            def visit(value):
                if isinstance(value, dict):
                    keys = {str(k).lower() for k in value}
                    copied_row = (
                        {"question", "choices", "answer"} <= keys
                        or {"question", "options", "gold"} <= keys
                        or {"question", "gold", "full_text"} <= keys
                    )
                    if copied_row:
                        fail(rel, "third_party_question_payload_requires_separate_review")
                        return True
                    return any(visit(v) for v in value.values())
                if isinstance(value, list):
                    return any(visit(v) for v in value)
                return False

            visit(data)

    def scan_bytes(rel: str, data: bytes, depth: int = 0) -> None:
        ext = PurePosixPath(rel).suffix.lower()
        if ext == ".zip":
            if depth:
                fail(rel, "nested_archive")
                return
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    members = archive.infolist()
                    if len(members) > 2000 or sum(m.file_size for m in members) > 100 * 1024 * 1024:
                        fail(rel, "archive_expansion_limit")
                        return
                    if archive.testzip():
                        fail(rel, "archive_crc")
                    for member in members:
                        if member.is_dir():
                            continue
                        nested = rel + "!" + member.filename
                        check_path(member.filename)
                        if (member.external_attr >> 16) & 0o170000 == 0o120000:
                            fail(nested, "archive_symlink")
                        scan_bytes(nested, archive.read(member), depth + 1)
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError):
                fail(rel, "unreadable_archive")
        elif ext == ".pdf":
            # Scan PDF text without extracting media or invoking model code.
            try:
                try:
                    from pypdf import PdfReader
                except ImportError:
                    proc = subprocess.run(["pdftotext", "-", "-"], input=data, capture_output=True, timeout=30)
                    if proc.returncode:
                        fail(rel, "pdf_text_extraction_failed")
                    else:
                        scan_text(rel, proc.stdout.decode("utf-8", errors="replace"))
                else:
                    reader = PdfReader(io.BytesIO(data))
                    scan_text(rel, "\n".join(page.extract_text() or "" for page in reader.pages))
            except (FileNotFoundError, subprocess.TimeoutExpired):
                fail(rel, "pdf_text_scan_unavailable")
            except Exception:
                fail(rel, "pdf_text_extraction_failed")
        elif ext in TEXT_EXTENSIONS or PurePosixPath(rel).name in SPECIAL_FILES:
            try:
                scan_text(rel, data.decode("utf-8"))
            except UnicodeDecodeError:
                fail(rel, "non_utf8_source")
        else:
            fail(rel, "unreviewed_extension")

    actual = set()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            fail(rel, "symlink")
            continue
        check_path(rel)
        if p.is_dir():
            continue
        if not p.is_file():
            fail(rel, "not_regular_file")
            continue
        actual.add(rel)
        data = p.read_bytes()
        record = {"path": rel, "size_bytes": len(data), "sha256": sha256(data)}
        inventory.append(record)
        limit = 50 * 1024 * 1024 if p.suffix.lower() in {".pdf", ".zip"} else 5 * 1024 * 1024
        if len(data) > limit:
            fail(rel, "file_size_limit")
            continue
        if rel not in expected:
            fail(rel, "outside_exact_allowlist")
        elif any(record[k] != expected[rel][k] for k in ("size_bytes", "sha256")):
            fail(rel, "allowlist_bytes_changed")
        scan_bytes(rel, data)
    for missing in sorted(set(expected) - actual):
        fail(missing, "missing_allowlisted_file")
    if "docs/PUBLICATION.md" not in actual:
        fail("docs/PUBLICATION.md", "missing_publication_scope_and_license_notes")
    return {"schema_version": 1, "passed": not errors, "file_count": len(inventory), "total_bytes": sum(x["size_bytes"] for x in inventory), "findings": errors, "files": inventory, "scope": "Static staging audit; does not establish dataset redistribution rights, legal clearance, or end-to-end model reproduction."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("root must be an existing staging directory")
    if args.output.resolve().is_relative_to(root):
        parser.error("output must be outside the staging directory")
    result = audit(root, json.loads(args.allowlist.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
