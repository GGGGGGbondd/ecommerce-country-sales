"""Rebuild and verify both datasets before refreshing the analysis inputs."""

from pathlib import Path
from shutil import copyfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATASETS = (
    ("08ecomm", "ecomm", "08ecomm_cleaned.csv"),
    ("global_superstore", "superstore", "Global_Superstore_cleaned.csv"),
)
ARTIFACTS = ("cleaning_summary.json", "cleaning_audit.csv", "verification.json")


def main():
    """Run both independent verifiers, then copy the verified files into place."""
    for label, script_name, _ in DATASETS:
        for step in ("clean", "verify"):
            subprocess.run(
                [sys.executable, str(HERE / f"{step}_{script_name}.py")],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            print(f"{label}: {step} passed", flush=True)

    # Published inputs are refreshed only after both datasets pass verification.
    cleaned_dir = ROOT / "data" / "cleaned"
    artifact_dir = ROOT / "data" / "cleaning_artifacts"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for label, _, csv_name in DATASETS:
        results = ROOT / "results" / label
        copyfile(results / csv_name, cleaned_dir / csv_name)
        for filename in ARTIFACTS:
            copyfile(results / filename, artifact_dir / f"{label}_{filename}")
    print("Verified analysis inputs refreshed under data/.")


if __name__ == "__main__":
    main()
