"""The web app: a small API over pipeline.analyze(), plus the static pages in web/.

    uvicorn skia.server:app

Analyses take 5 to 60 seconds, so they run as background jobs. A finished analysis is
saved and served from disk the next time.
"""

import contextvars
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import confidence, multisector, pipeline
from .config import DATA_DIR, MODEL_DIR
from .download import fetch_key, fetch_pixels, find_sectors
from .views import EARTH_RADII_PER_SUN

log = logging.getLogger("skia")
WEB_DIR = Path(__file__).parent / "web"
RESULT_DIR = DATA_DIR / "results"
MAX_UPLOAD = 8 * 1024 * 1024
MAX_JOBS, MAX_WAITING = 200, 20

app = FastAPI(title="Skia")
workers = ThreadPoolExecutor(2)
jobs: OrderedDict[str, dict] = OrderedDict()
lock = threading.Lock()


class Analyze(BaseModel):
    tic: int = Field(gt=0, lt=10**11)
    sector: int | None = Field(default=None, gt=0, lt=1000)  # None: several sectors together
    pixels: bool = False


class Sandbox(BaseModel):
    tic: int = Field(gt=0, lt=10**11)
    sector: int = Field(gt=0, lt=1000)
    radius_earth: float = Field(ge=0.5, le=20)
    period_d: float = Field(ge=0.5, le=12)


def model_version() -> str:
    """Changes with the checkpoint or its "not sure" threshold, so old results are not reused."""
    path = MODEL_DIR / pipeline.MODEL_FILE
    if not path.exists():
        return "rules"
    sure = pipeline.sure_from()
    joined = MODEL_DIR / pipeline.SECTOR_MODEL_FILE
    return (confidence.model_id(path) + (f"-{sure:.2f}" if sure else "")
            + (f"-{confidence.model_id(joined)}" if joined.exists() else ""))


RESULT_FORMAT = 6  # raise when analyze() returns something new, so old saved results are not reused
VERSION = f"{model_version()}_{RESULT_FORMAT}"


def start(work) -> dict:
    """Queue work(progress) and return the job. Old finished jobs are forgotten."""
    with lock:
        if sum(j["status"] in ("waiting", "running") for j in jobs.values()) >= MAX_WAITING:
            raise HTTPException(503, "Too many analyses are waiting. Try again in a minute.")
        for old in [k for k, j in jobs.items() if j["status"] in ("done", "failed")]:
            if len(jobs) < MAX_JOBS:
                break
            del jobs[old]
        job = {"id": uuid.uuid4().hex, "status": "waiting", "step": "Waiting for a free worker",
               "result": None, "error": None}
        jobs[job["id"]] = job

    def run():
        job["status"] = "running"
        try:
            job["result"] = work(lambda step: job.update(step=step))
            job["status"] = "done"
        except ValueError as err:  # raised by us, with a message fit for the page
            job.update(status="failed", error=str(err))
        except OSError:
            log.exception("Archive request failed")
            job.update(status="failed", error="NASA's archive did not answer. Try again in a minute.")
        except Exception:
            log.exception("Analysis failed")
            job.update(status="failed", error="The analysis stopped unexpectedly. The server log has the details.")

    # The visitor's request context goes along: the hosted app needs it to ask for a GPU.
    workers.submit(contextvars.copy_context().run, run)
    return {"id": job["id"]}


def light_curve(tic: int, sector: int) -> dict:
    found = find_sectors(tic, [sector])
    if not found:
        raise ValueError(f"TIC {tic} has no 2-minute data in sector {sector}")
    return fetch_key(tic, sector, found[sector], allow_local=True)


@app.get("/api/stars/{tic}/sectors")
def sectors(tic: int):
    if not 0 < tic < 10**11:
        raise HTTPException(422, "That is not a TIC number")
    try:
        return {"tic": tic, "sectors": sorted(find_sectors(tic))}
    except OSError as err:
        raise HTTPException(502, "NASA's archive did not answer. Try again in a minute.") from err


def analyze_together(tic: int, progress) -> dict:
    """Up to MAX_SECTORS sectors of one star, searched as one."""
    progress("Looking up the star's sectors")
    found = find_sectors(tic)
    if not found:
        raise ValueError(f"TIC {tic} has no 2-minute data")
    if len(found) == 1:
        raise ValueError(f"TIC {tic} has only one sector, so there is nothing to combine")
    chosen = multisector.choose_sectors(found)
    saved = RESULT_DIR / f"tic{tic}_s{'-'.join(map(str, chosen))}_{VERSION}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    progress(f"Fetching {len(chosen)} sectors from NASA")
    with ThreadPoolExecutor(4) as pool:
        lcs = list(pool.map(lambda s: fetch_key(tic, s, found[s], allow_local=True), chosen))
    result = pipeline.analyze(lcs, progress=progress)
    save(saved, result)
    return result


def save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{uuid.uuid4().hex}.part")
    part.write_text(json.dumps(result, allow_nan=False))
    part.replace(path)


@app.post("/api/analyze", status_code=202)
def analyze(request: Analyze):
    if request.sector is None:
        if request.pixels:
            raise HTTPException(422, "The pixel check needs one sector")
        return start(lambda progress: analyze_together(request.tic, progress))
    name = f"tic{request.tic}_s{request.sector:04d}_{VERSION}{'_px' if request.pixels else ''}.json"
    saved = RESULT_DIR / name

    def work(progress):
        if saved.exists():
            return json.loads(saved.read_text())
        progress("Fetching the light curve from NASA")
        lc = light_curve(request.tic, request.sector)
        pixels = (lambda: fetch_pixels(request.tic, request.sector)) if request.pixels else None
        result = pipeline.analyze(lc, fetch_pixels=pixels, progress=progress)
        save(saved, result)
        return result

    return start(work)


@app.post("/api/upload", status_code=202)
async def upload(file: UploadFile):
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "The file is over 8 MB")
    try:
        lc = pipeline.read_csv(raw)
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    return start(lambda progress: pipeline.analyze(lc, progress=progress))


@app.post("/api/sandbox", status_code=202)
def sandbox(request: Sandbox):
    def work(progress):
        from .inject import inject

        progress("Fetching the light curve from NASA")
        lc = light_curve(request.tic, request.sector)
        rng = np.random.default_rng(int(time.time()))
        planet = inject(lc, request.radius_earth, request.period_d, rng)
        if planet is None:
            raise ValueError("This star's radius is unknown, so a planet cannot be scaled to it")
        result = pipeline.analyze(planet, max_signals=1, fit=False, progress=progress)
        found = result["signals"][0]["ephemeris"] if result["signals"] else None
        alias = pipeline.match_period(found["period_d"], request.period_d) if found else None
        depth = (request.radius_earth / (lc["radius"] * EARTH_RADII_PER_SUN)) ** 2
        return {**result, "injected": {"radius_earth": request.radius_earth, "period_d": request.period_d,
                                       "depth_ppm": round(depth * 1e6, 1), "recovered": alias is not None,
                                       "alias": alias}}

    return start(work)


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "That analysis is no longer available. Run it again.")
    return jobs[job_id]


@app.get("/api/metrics")
def metrics():
    """What training measured, or null before any model is published. Never made-up numbers."""
    out = {}
    for name in ("metrics", "measurements", "sector_measurements"):
        path = MODEL_DIR / f"{name}.json"
        out[name] = json.loads(path.read_text()) if path.exists() else None
    out["confidence"] = confidence.load(MODEL_DIR / pipeline.MODEL_FILE)
    return out


@app.get("/api/predictions")
def predictions():
    """Model scores for the held-out stars, for the results table."""
    import pandas as pd

    path = MODEL_DIR / "predictions.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df[df["split"].isin(["test", "holdout"])]
    return json.loads(df.to_json(orient="records"))


@app.get("/api/candidates")
def candidates():
    """Unconfirmed TESS candidates, ranked, and how the ranking was checked."""
    import pandas as pd

    table, check = MODEL_DIR / "candidates.csv", MODEL_DIR / "candidates.json"
    if not (table.exists() and check.exists()):
        return {"check": None, "rows": []}
    return {"check": json.loads(check.read_text()),
            "rows": json.loads(pd.read_csv(table).to_json(orient="records"))}


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
