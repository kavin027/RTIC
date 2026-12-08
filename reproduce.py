"""Rebuild the manuscript's Table 4 using the pinned public numerical archive."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd


def extract(archive, destination):
    with ZipFile(archive) as bundle:
        root = destination.resolve()
        for member in bundle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"Invalid member path: {member}")
        bundle.extractall(destination)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("rtic-results"),
                        help="Empty or new directory for the regenerated files")
    parser.add_argument("--all", action="store_true",
                        help="Also run all checks in the numerical companion")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O; the archived verifier uses assertions.")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Choose a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    resources = Path(__file__).resolve().parent / "reproduction"
    archive = resources / "ESM_1.zip"
    expected = (resources / "ESM_1.sha256").read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Numerical archive checksum mismatch")

    with tempfile.TemporaryDirectory(dir=output) as work:
        bundle = Path(work) / "bundle"
        component = Path(work) / "factorial"
        derived = Path(work) / "derived"
        extract(archive, bundle)
        extract(bundle / "factorial-contrast-public.zip", component)
        derived.mkdir()
        subprocess.run([sys.executable, "-B", "derive.py", "four-cell-evidence-public.zip",
                        "--output", str(derived)], cwd=component, check=True)
        subprocess.run([sys.executable, "-B", "tables.py", "--input", str(derived),
                        "--output", str(derived)], cwd=component, check=True)
        primary = pd.read_csv(derived / "primary.csv")
        pd.testing.assert_frame_equal(primary, pd.read_csv(component / "expected/primary.csv"),
                                      check_exact=False, rtol=1e-10, atol=1e-10)
        # Compare the table body to the public manuscript fragment. Footnotes are editorial.
        def body(path):
            return path.read_text(encoding="utf-8").split(r"\begin{tabular}")[1].split(r"\end{tabular}")[0]
        if body(derived / "factorial-table.tex") != body(bundle / "display/factorial-table.tex"):
            raise ValueError("Generated Table 4 body differs from the printed table")
        paired = primary.dropna(subset=["simultaneous_low_pp", "simultaneous_high_pp"])
        assert len(paired) == 4 and np.isfinite(paired["estimate_pp"]).all()
        if args.all:
            subprocess.run([sys.executable, "-B", "verify_release.py"], cwd=bundle, check=True)
        (output / "table4.tex").write_bytes((derived / "factorial-table.tex").read_bytes())
        (output / "table4.csv").write_bytes((derived / "primary.csv").read_bytes())
        cols = ["registry_budget", "contrast", "estimate_pp", "simultaneous_low_pp", "simultaneous_high_pp"]
        paired[cols].to_csv(output / "paired_intervals.csv", index=False)
        print("\nVerified Table 4 against the printed table and unrounded reference estimates.")
        print(paired[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"Results written to {output}")


if __name__ == "__main__":
    run()
