"""Runs Skia on a free Hugging Face Space (ZeroGPU hardware).

The code and the trained model both come from GitHub, at one fixed commit. To publish a new
model or a new version of the app, push it to GitHub and change REVISION below.
"""

import spaces  # first: it has to load before torch

import io
import logging
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

REVISION = "3807e53e5d49d645353f033eccbc23444e0a798d"
SOURCE = f"https://codeload.github.com/revanthreddy0906/skia/tar.gz/{REVISION}"

home = Path("/tmp/skia")
os.environ.setdefault("SKIA_DATA_DIR", str(home / "data"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(home / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(home / "matplotlib"))


def fetch_code() -> Path:
    """Unpack the repository and return its folder."""
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    archive.extractall(home / "code", filter="data")
    return home / "code" / archive.getnames()[0].split("/")[0]


sys.path.insert(0, str(fetch_code() / "src"))

import uvicorn
from spaces.zero import ZeroGPUMiddleware

from skia import pipeline
from skia.config import MODEL_DIR
from skia.server import app
from skia.train import Ensemble

log = logging.getLogger("skia")
on_cpu = pipeline.load_model()
on_gpu = Ensemble.load(MODEL_DIR / pipeline.MODEL_FILE)
for network in on_gpu.models:
    network.to("cuda" if os.environ.get("SPACES_ZERO_GPU") else "cpu")


@spaces.GPU(duration=10)
def predict_on_gpu(views, scalars):
    return on_gpu.predict(views, scalars)


class SharedGPU:
    """The ensemble on the shared GPU, or on the CPU when no GPU is free. Same numbers."""

    arch, models = on_cpu.arch, on_cpu.models
    on_cpu = on_cpu  # explanations ask thousands of small questions, which would waste GPU quota

    def predict(self, views, scalars):
        try:
            return predict_on_gpu(views, scalars)
        except Exception as err:  # out of quota, queue too long, ...
            log.warning("Classifying on the CPU instead: %s", err)
            return on_cpu.predict(views, scalars)


shared = SharedGPU()
pipeline.load_model = lambda: shared
app.add_middleware(ZeroGPUMiddleware)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
