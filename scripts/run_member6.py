"""Run Member 6 XAI checks, deletion evaluation, and optional dashboard."""

from __future__ import annotations

import argparse
import importlib.metadata
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = (
    "streamlit",
    "shap",
    "torch",
    "stable-baselines3",
    "sb3-contrib",
)


def check_packages() -> bool:
    print("\n===== MEMBER 6 PACKAGE CHECK =====")
    all_found = True

    for package in REQUIRED_PACKAGES:
        try:
            version = importlib.metadata.version(package)
            print(f"[OK] {package}: {version}")
        except importlib.metadata.PackageNotFoundError:
            print(f"[MISSING] {package}")
            all_found = False

    return all_found


def run_tests() -> bool:
    print("\n===== MEMBER 6 TEST SUITE =====")

    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/m6",
        "-q",
        "-s",
        "--confcutdir=tests/m6",
    ]

    result = subprocess.run(command, cwd=ROOT)
    return result.returncode == 0


def run_deletion_evaluation(profiles: str, seed: int) -> bool:
    print("\n===== MEMBER 6 DELETION EVALUATION =====")

    command = [
        sys.executable,
        "scripts/evaluate_member6_deletion.py",
        "--profiles",
        profiles,
        "--seed",
        str(seed),
    ]

    result = subprocess.run(command, cwd=ROOT)
    return result.returncode == 0


def launch_dashboard(host: str, port: int) -> None:
    print("\n===== LAUNCHING MEMBER 6 DASHBOARD =====")
    print(f"URL: http://{host}:{port}")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app/streamlit_app.py",
        "--server.address",
        host,
        "--server.port",
        str(port),
    ]

    subprocess.run(command, cwd=ROOT, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Member 6 XAI validation and dashboard."
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip the Member 6 pytest suite.",
    )
    parser.add_argument(
        "--evaluate-deletion",
        action="store_true",
        help="Run the SHAP top-feature deletion evaluation.",
    )
    parser.add_argument(
        "--profiles",
        default="mixed,careless,fast,forgetful,slow",
        help="Comma-separated DQN profiles for deletion evaluation.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Streamlit dashboard after validation.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)

    args = parser.parse_args()

    if not check_packages():
        return 1

    if not args.skip_tests and not run_tests():
        print("\n[FAILED] Member 6 tests did not pass.")
        return 1

    if args.evaluate_deletion:
        if not run_deletion_evaluation(args.profiles, args.seed):
            print("\n[FAILED] Deletion evaluation did not complete.")
            return 1

    if args.dashboard:
        launch_dashboard(args.host, args.port)

    print("\n[OK] Requested Member 6 tasks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
