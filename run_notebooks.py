#!/usr/bin/env python3
"""Execute the revision notebooks in fresh Julia processes (Python standard library only)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = (
    "Paper-01-NoiseLevel.ipynb",
    "Paper-06-ResidualBounds.ipynb",
    "Paper-07-Deblurring-TV.ipynb",
    "Paper-08-LowRankInpainting-TwoBumps.ipynb",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", choices=NOTEBOOKS)
    parser.add_argument("--julia", default="julia", help="Julia 1.11.7 executable")
    args = parser.parse_args()
    env = os.environ.copy()
    env.setdefault("GKSwstype", "100")  # off-screen GR rendering
    for name in args.notebooks or NOTEBOOKS:
        notebook = json.loads((ROOT / name).read_text())
        source = []
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source.append(f'println("Executing {name}, cell {i}"); flush(stdout)\n')
                source.append("".join(cell["source"]) + "\n")
        # Julia resolves nested include paths against the script's directory.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jl", prefix=".run-", dir=ROOT, delete=False) as script:
            script.write("\n".join(source))
            script_path = Path(script.name)
        try:
            subprocess.run([args.julia, "--startup-file=no", f"--project={ROOT}", str(script_path)],
                           cwd=ROOT, env=env, check=True)
        finally:
            script_path.unlink()


if __name__ == "__main__":
    main()
