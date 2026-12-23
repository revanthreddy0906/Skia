import io

import numpy as np
import pytest
from astropy.io import fits

from skia import download


def fake_fits(tic=42, sector=5, n=50):
    quality = np.zeros(n, "int32")
    quality[3] = download.MOMENTUM_DUMP_BIT
    time = 1400 + np.arange(n) * 0.01
    time[7] = np.nan
    columns = [fits.Column("TIME", "D", array=time), fits.Column("QUALITY", "J", array=quality)]
    columns += [fits.Column(c, "E", array=np.ones(n)) for c in download.FLOAT_COLUMNS]
    head = fits.PrimaryHDU()
    head.header.update(TICID=tic, SECTOR=sector, CAMERA=1, TESSMAG=9.5, TEFF=5700.0,
                       LOGG=4.4, RADIUS=1.0, RA_OBJ=10.0, DEC_OBJ=-5.0)
    out = io.BytesIO()
    fits.HDUList([head, fits.BinTableHDU.from_columns(columns)]).writeto(out)
    return out.getvalue()


def test_extract_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "LIGHTCURVE_DIR", tmp_path / "keep")
    monkeypatch.setattr(download, "_get", lambda url: fake_fits())
    lc = download.fetch_key(42, 5, "some/key", allow_local=True)
    assert len(lc["time"]) == 48  # one momentum dump and one missing time dropped
    assert len(lc["momentum_dumps"]) == 1
    monkeypatch.setattr(download, "_get", lambda url: pytest.fail("should use the saved copy"))
    again = download.fetch_key(42, 5, "some/key")
    np.testing.assert_array_equal(again["time"], lc["time"])
    assert again["time"].dtype == "float64" and again["tmag"] == 9.5
    assert [p.name for p in (tmp_path / "keep").iterdir()] == ["tic42_s0005.npz"]


def test_bulk_download_is_refused_off_kaggle(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "LIGHTCURVE_DIR", tmp_path)
    monkeypatch.setattr(download, "ON_KAGGLE", False)
    with pytest.raises(RuntimeError, match="Kaggle"):
        download.fetch_key(42, 5, "some/key")


def test_folder_and_nearest_sector():
    assert download._folder(100100827, 2) == "tess/public/tid/s0002/0000/0001/0010/0827/"
    assert download.nearest_sector({1: "", 28: "", 60: ""}, near_btjd=1330) == 1
    assert download.nearest_sector({1: "", 28: "", 60: ""}, near_btjd=2950) == 60
