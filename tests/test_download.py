import sys
import types

import numpy as np
import pytest

from skia import download


class FakeLightCurve(dict):
    meta = {"SECTOR": 5}
    time = types.SimpleNamespace(value=np.array([1400.0, 1400.1, 1400.2]))


def fake_lightkurve(seen):
    lc = FakeLightCurve({c: np.array([1.0, 2.0, 3.0]) for c in download.COLUMNS})

    class Result:
        def download(self, download_dir, quality_bitmask):
            raw = download.Path(download_dir) / "raw.fits"
            raw.write_bytes(b"x")
            seen.append(raw)
            return lc

    return types.SimpleNamespace(search_lightcurve=lambda *a, **k: [Result()])


def test_raw_file_is_deleted_and_extract_kept(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setitem(sys.modules, "lightkurve", fake_lightkurve(seen))
    monkeypatch.setattr(download, "LIGHTCURVE_DIR", tmp_path / "keep")
    monkeypatch.setattr(download, "SCRATCH_DIR", tmp_path / "scratch")
    download.fetch_star(42, allow_local=True)
    assert seen and not seen[0].exists()
    assert list((tmp_path / "scratch").iterdir()) == []
    saved = download.load_extract(42)
    assert saved["sector"] == 5
    assert saved["time"].dtype == "float64"


def test_download_is_refused_off_kaggle(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "LIGHTCURVE_DIR", tmp_path)
    monkeypatch.setattr(download, "ON_KAGGLE", False)
    with pytest.raises(RuntimeError, match="Kaggle"):
        download.fetch_star(42)
