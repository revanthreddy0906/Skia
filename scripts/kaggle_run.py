"""Send a notebook to Kaggle, and fetch the trained model back.

    uv run python scripts/kaggle_run.py build --user NAME     Skia 1: dataset (CPU)
    uv run python scripts/kaggle_run.py train --user NAME     Skia 2: training (GPU)
    uv run python scripts/kaggle_run.py fetch --user NAME     download models/ (a few MB)

build and train START A RUN on Kaggle as soon as they are sent. Notebooks are private.
They clone the main branch from GitHub, so push your changes there first.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLES = {"build": "Skia 1 build dataset", "train": "Skia 2 train models"}


def slug(step):
    return TITLES[step].lower().replace(" ", "-")


def metadata(step, user):
    return {
        "id": f"{user}/{slug(step)}", "title": TITLES[step], "code_file": f"{step}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": step == "train", "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "model_sources": [],
        "kernel_sources": [f"{user}/{slug('build')}"] if step == "train" else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=["build", "train", "fetch"])
    parser.add_argument("--user", required=True, help="your Kaggle username")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.step == "fetch":
            subprocess.run(["kaggle", "kernels", "output", f"{args.user}/{slug('train')}", "-p", tmp], check=True)
            files = [p for p in Path(tmp).rglob("*") if p.is_file() and p.parent.name == "models"]
            if not files:
                raise SystemExit("That run has no models folder. Did it finish?")
            (ROOT / "models").mkdir(exist_ok=True)
            for p in files:
                shutil.copy(p, ROOT / "models" / p.name)
            print(f"Copied {len(files)} files to models/")
            return
        shutil.copy(ROOT / "kaggle" / args.step / f"{args.step}.ipynb", tmp)
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(metadata(args.step, args.user), indent=1))
        subprocess.run(["kaggle", "kernels", "push", "-p", tmp], check=True)


if __name__ == "__main__":
    main()
