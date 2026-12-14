"""CPU-only navigation, contract tests, integrity checks, and explicit paper builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FROZEN = (
    "review4_holmes_runtime", "review4_mvp_runtime",
    "review4_sparse_online", "review4_see_or_think",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def run(command):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def status(_args):
    print("V-MAP | CPU-only status; recorded PIDs are not live process checks.")
    found = False
    for name in (
        "results/review3/supervisor_status.json",
        "results/review4/pending_supervisor_status.json",
        "results/review4/see_or_think/summary.json",
        "results/review3/report_updater_ready.json",
    ):
        path = ROOT / name
        if not path.exists():
            continue
        found = True
        value = read_json(path)
        selected = {k: value[k] for k in (
            "stage", "status", "updated_at", "completed", "expected", "n",
            "ready", "actual_pdf_pages", "extracted_source_rebuild_passed",
            "published_at_taipei", "best_single_test", "success",
        ) if k in value}
        if isinstance(value.get("jobs"), dict):
            selected["jobs"] = {
                k: {field: job[field] for field in ("stage", "completed", "expected", "pid") if field in job}
                for k, job in value["jobs"].items() if isinstance(job, dict)
            }
        emit({"source": name, "recorded": selected})
    public_status = ROOT / "docs/STATUS.md"
    if public_status.exists():
        print("\n--- docs/STATUS.md (published snapshot, not a live GPU monitor) ---")
        print(public_status.read_text(encoding="utf-8"))
    elif not found:
        print("No local status JSON or public status snapshot. See README.md.")
    print("No collectors, supervisors, inference, or model downloads were started.")
    return 0


def test(_args):
    failures = 0
    for pattern in ("test_contracts.py", "test_round2.py"):
        path = ROOT / "tests" / pattern
        if not path.is_file():
            print(f"Missing required test file: tests/{pattern}", file=sys.stderr)
            return 2
        failures |= bool(run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"]))
    return int(failures)


def verify(_args):
    checks, missing, failures = [], [], []

    def check(relative, expected, origin):
        path = ROOT / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            failures.append(f"Unsafe repository path in {origin}: {relative}")
        elif not path.is_file():
            missing.append(f"{origin}: {relative}")
        elif sha256(path) != expected:
            failures.append(f"SHA-256 mismatch: {relative} ({origin})")
        else:
            checks.append(f"SHA-256: {relative} ({origin})")

    for name in FROZEN:
        config = ROOT / "configs" / (name + ".json")
        if not config.exists():
            missing.append(f"configs/{name}.json (frozen source bindings unavailable)")
            continue
        for relative, expected in read_json(config).get("source_sha256", {}).items():
            check(relative, expected, f"configs/{name}.json")

    manifest = ROOT / "docs/public_artifacts.json"
    if manifest.exists():
        for relative, expected in read_json(manifest).get("files", {}).items():
            check(relative, expected, "docs/public_artifacts.json")

    for metadata, bindings in (
        ("results/review3/report_updater_ready.json", {
            "template/main.pdf": "pdf_sha256", "template/paper_sources.zip": "source_zip_sha256"}),
        ("template/report_audit.json", {"template/main.pdf": "pdf_sha256"}),
        ("template/package_audit.json", {"template/paper_sources.zip": "source_zip_sha256"}),
    ):
        path = ROOT / metadata
        if path.exists():
            data = read_json(path)
            for relative, key in bindings.items():
                if key in data:
                    check(relative, data[key], metadata)

    archive = ROOT / "template/paper_sources.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as packaged:
            bad = packaged.testzip()
            unsafe = [name for name in packaged.namelist()
                      if Path(name).is_absolute() or ".." in Path(name).parts]
            if bad or unsafe:
                failures.append(f"ZIP CRC/path check failed: {bad or unsafe}")
            else:
                checks.append(f"ZIP CRC/path check: {len(packaged.namelist())} members")
    else:
        missing.append("template/paper_sources.zip (CRC not checked)")
    emit({
        "status": "failed" if failures else "available_integrity_checks_passed" if checks else "unverified",
        "checks": checks, "unavailable": missing, "failures": failures,
        "scope": "Stored SHA bindings and ZIP CRC only; no new source rebuild, PDF visual audit, or science validation.",
        "external_raw_model_dataset_reaudit": "UNVERIFIED: not performed by this CPU command, even when local raw files exist.",
        "see_or_think_independent_science_audit": "Not established by source hash checks; consult docs/STATUS.md.",
    })
    return 1 if failures else 0 if checks else 2


def paper(args):
    if args.update_local:
        required = [
            "HANDOFF.md", "results/review3/report_updater_ready.json",
            "results/review3/policy_comparison.json", "results/review3/policy_audit.json",
            "results/review3/independent_audit.json",
        ]
        absent = [p for p in required if not (ROOT / p).is_file()]
        if absent:
            print("Local evidence updater requires the original runtime workspace. Missing: " + ", ".join(absent), file=sys.stderr)
            return 2
        if read_json(ROOT / required[1]).get("ready") is not True:
            print("Ready marker is not true; inspect updater state/lock before continuing.", file=sys.stderr)
            return 2
        # The updater itself rechecks all required raw/audit/config hashes under its lock.
        return run([sys.executable, "scripts/update_review3_report.py"])
    required = ("template/build_report.py", "template/paper_data.json", "template/review3_data.json")
    if not all((ROOT / p).is_file() for p in required):
        absent = [p for p in required if not (ROOT / p).is_file()]
        print("Paper rebuild unavailable: missing " + ", ".join(absent) +
              ". The public release can omit private historical evidence snapshots; "
              "this command cannot reconstruct them from sanitized summaries. "
              "Use the published PDF and project.py verify. See docs/REPRODUCIBILITY.md.", file=sys.stderr)
        return 2
    return run([sys.executable, "template/build_report.py"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("status", status), ("test", test), ("verify", verify)):
        commands.add_parser(name).set_defaults(handler=handler)
    paper_parser = commands.add_parser("paper", help="Explicit CPU paper snapshot build; needs Tectonic and plotting/PDF dependencies")
    paper_parser.add_argument("--update-local", action="store_true", help="Use original runtime evidence updater instead of the portable snapshot")
    paper_parser.set_defaults(handler=paper)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
