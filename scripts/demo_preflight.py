from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
APP_CONFIG = REPO_ROOT / "ar_glasses_app" / "src" / "config.ts"
KNOWN_FACES_DIR = REPO_ROOT / "ar_glasses_poc" / "data" / "known_faces"
MEMORIES_DIR = REPO_ROOT / "ar_glasses_poc" / "data" / "memories"


def _check_file(path: Path, label: str) -> tuple[str, bool]:
    return (f"PASS: {label} present at {path}" if path.exists() else f"FAIL: {label} missing at {path}", path.exists())


def _check_known_faces() -> tuple[str, bool]:
    if not KNOWN_FACES_DIR.exists():
        return (f"FAIL: known faces dir missing at {KNOWN_FACES_DIR}", False)
    people = [child for child in KNOWN_FACES_DIR.iterdir() if child.is_dir()]
    if not people:
        return ("WARN: no enrolled known faces found; recognition demo will only show Unknown", True)
    return (f"PASS: found {len(people)} known face folder(s)", True)


def _check_memories() -> tuple[str, bool]:
    if not MEMORIES_DIR.exists():
        return (f"FAIL: memories dir missing at {MEMORIES_DIR}", False)
    files = list(MEMORIES_DIR.glob("*.json"))
    if not files:
        return ("WARN: no memory JSON files found; prompts will be minimal", True)
    return (f"PASS: found {len(files)} memory file(s)", True)


def _check_app_config() -> tuple[str, bool]:
    text = APP_CONFIG.read_text(encoding="utf-8")
    worker_match = re.search(r'WORKER_URL:\s*"([^"]+)"', text)
    glasses_match = re.search(r'GLASSES_WS_URL:\s*"([^"]+)"', text)
    worker_url = worker_match.group(1) if worker_match else "<missing>"
    glasses_url = glasses_match.group(1) if glasses_match else "<missing>"
    if worker_url == "http://192.168.1.100:8000":
        return (
            f"WARN: WORKER_URL still set to placeholder-like default ({worker_url}); verify it matches your laptop IP",
            True,
        )
    return (f"PASS: app config points to worker {worker_url} and glasses {glasses_url}", True)


def _run_tests() -> tuple[str, bool]:
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return ("PASS: smoke tests passed", True)
    last_lines = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-12:])
    return (f"FAIL: smoke tests failed\n{last_lines}", False)


def main() -> int:
    checks = [
        _check_file(REPO_ROOT / "main.py", "vision worker entrypoint"),
        _check_file(REPO_ROOT / "ar_glasses_firmware" / "emulator.py", "glasses emulator"),
        _check_known_faces(),
        _check_memories(),
        _check_app_config(),
        _run_tests(),
    ]

    print("BackupBrain demo preflight")
    print("=" * 28)
    ok = True
    for message, passed in checks:
        print(message)
        ok = ok and passed

    print("=" * 28)
    if ok:
        print("READY: demo path passed preflight")
        return 0
    print("BLOCKED: fix failures before demo")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())