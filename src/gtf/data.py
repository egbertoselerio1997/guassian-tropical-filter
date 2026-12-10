"""Loaders for the throttled-sewer case studies (hourly, right-labelled: value at T covers (T-1h, T]).

Every loader returns a DataFrame with `q` (forecast target) and `rain` [mm/h]; other columns are diagnostics
that are never model inputs. Test periods were fixed before any modelling (TEST_START).
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

TEST_START = {"koeln": pd.Timestamp("2019-01-01"), "bellinge": pd.Timestamp("2018-01-01"),
              "dhi": pd.Timestamp("2024-11-01"),
              # second sealed test (fixed after the first test, before any modelling on these blocks)
              "fehraltorf": pd.Timestamp("2018-10-01"), "bellinge20": pd.Timestamp("2020-01-01")}


def load_koeln() -> pd.DataFrame:
    """Koeln-Weiden WWTP (Germany) 2017-2019, Zenodo 10.5281/zenodo.6992694 (CC BY 4.0), 15 min -> 1 h.

    q: WWTP inflow [l/s] (mean), throttled at ~708 l/s; rain [mm/h]; lvl_storage: storage-sewer level [m NHN]
    (diagnostic only). Logger zero-dropouts of the levels are set to NaN.
    """
    k = pd.read_csv(RAW / "koeln_weiden" / "wtp_network_rain.csv", sep=";", parse_dates=["Timestamp"])
    k = k.set_index("Timestamp").asfreq("15min")
    k.columns = ["rain_rate", "lvl_1", "lvl_2", "lvl_3", "lvl_storage", "q"]
    lv = ["lvl_1", "lvl_2", "lvl_3", "lvl_storage"]
    k[lv] = k[lv].where(k[lv] > 1.0)
    k["rain"] = k["rain_rate"] * 15.0
    out = k[["q"] + lv].resample("h", label="right", closed="right").mean()
    out["rain"] = k["rain"].resample("h", label="right", closed="right").sum(min_count=1)
    out.index.name = "time"
    return out[["q", "rain", "lvl_storage"]]


def load_dhi() -> pd.DataFrame:
    """DHI WaterBench WWTP inflow (Denmark) 2023-11 .. 2025-02 (CC BY-NC 4.0), hourly. q [m3/h], rain [mm/h]."""
    d = pd.read_csv(RAW / "dhi_inflow" / "data.csv", parse_dates=["time"]).set_index("time")
    d = d.rename(columns={"flow": "q", "acc_precip": "rain"}).asfreq("h")
    d.index.name = "time"
    return d[["q", "rain"]]


BELLINGE_PERIOD = (pd.Timestamp("2015-01-01 01:00"), pd.Timestamp("2020-01-01 00:00"))
_EPOCH = pd.Timestamp("1970-01-01")


def _svk_hourly(z, name: str) -> pd.Series:
    """SVK tipping-bucket series (backward 'mean step' intensity in um/s, UTC) -> depth [mm] over (T-1h, T]."""
    t = pd.read_csv(io.BytesIO(z.read(f"#3a_Raingauges/{name}_ts.txt")), sep=";", skiprows=1,
                    parse_dates=["Time"], index_col="Time").iloc[:, 0]
    t = t[~t.index.duplicated()].sort_index()
    sec = ((t.index - _EPOCH) / pd.Timedelta(seconds=1)).to_numpy(float)
    depth = np.r_[0.0, np.cumsum(t.to_numpy(float)[1:] * np.diff(sec) / 1000.0)]
    grid = pd.date_range(t.index[0].ceil("h"), t.index[-1].floor("h"), freq="h")
    cum = np.interp(((grid - _EPOCH) / pd.Timedelta(seconds=1)).to_numpy(float), sec, depth)
    return pd.Series(np.r_[np.nan, np.diff(cum)], index=grid)


def _scada_hourly(z, stem: str) -> pd.Series:
    """1-min cleaned SCADA series (value_no_errors) -> right-labelled hourly mean (>= 30 valid minutes)."""
    with z.open(f"2_cleaned_data/{stem}_System2000p1_proc_v6.csv") as fh:
        s = pd.read_csv(fh, usecols=["time", "value_no_errors"], index_col="time",
                        parse_dates=["time"])["value_no_errors"]
    s = s[~s.index.duplicated()].sort_index()
    r = s.resample("h", label="right", closed="right")
    return r.mean().where(r.count() >= 30)


def load_bellinge(period=BELLINGE_PERIOD, cache_name: str = "bellinge_hourly.parquet") -> pd.DataFrame:
    """Bellinge (Odense, Denmark) combined sewer 2015-2019 (Pedersen et al. 2021, figshare 12509249, CC BY 4.0).

    q: water level at the G71F05R basin inlet chamber [mm], capped near the weir crest (~0.5 m) when the
    throttle is exceeded and the excess spills to the storage basin. rain: mean of SVK gauges 5425, 5427 [mm/h].
    Diagnostics (never inputs): lvl_basin [m], pump [m3/h] (basin drain-down pump G71F68Y).
    """
    cache = INTERIM / cache_name
    if not cache.exists():
        import zipfile
        zr = zipfile.ZipFile(RAW / "bellinge" / "rain_gauges.zip")
        zs = zipfile.ZipFile(RAW / "bellinge" / "2_cleaned_data.zip")
        rain = pd.concat([_svk_hourly(zr, g) for g in ("5425", "5427")], axis=1).mean(axis=1)
        out = pd.DataFrame({"q": 1000.0 * _scada_hourly(zs, "G71F05R_LevelInlet"),
                            "lvl_basin": _scada_hourly(zs, "G71F05R_LevelBasin"),
                            "pump": 3600.0 * _scada_hourly(zs, "G71F68Yp1")})
        idx = pd.date_range(*period, freq="h")
        out = out.reindex(idx)
        out["rain"] = rain.reindex(idx)
        out.index.name = "time"
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache)
    return pd.read_parquet(cache)[["q", "rain", "lvl_basin", "pump"]]


BELLINGE20_PERIOD = (BELLINGE_PERIOD[0], pd.Timestamp("2020-10-12 00:00"))  # end of the System2000 SCADA record


def load_bellinge20() -> pd.DataFrame:
    """Bellinge extended to the end of the SCADA record, with the test block 2020-01-01 .. 2020-10-12 of the second
    sealed test."""
    return load_bellinge(BELLINGE20_PERIOD, "bellinge20_hourly.parquet")


def load_fehraltorf() -> pd.DataFrame:
    """WWTP Fehraltorf (Switzerland), Urban Water Observatory (Blumensaat et al., Eawag, doi 10.25678/000991).

    q: validated WWTP inflow [l/s] (10-min PLS record, inflow meter until 2017 then outlet meter), right-labelled
    hourly mean of >= 3 of 6 values; throttled at the biological treatment capacity (~155-165 l/s), the excess
    goes to the storm tank at the plant. rain: gauge r02 (school) [mm/h]; the 1-min file lists non-zero minutes
    only, so hours inside the gauge record without entries are zero.
    """
    cache = INTERIM / "fehraltorf_hourly.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    import zipfile
    z = zipfile.ZipFile(RAW / "uwo_fehraltorf" / "swmm_qinobs.zip")
    p = "swmm_mdl_fehraltorf_qinobs_rev/"
    lines = z.read(p + "_ref_data/link_2_f00_lps_utc0_5min_apr16_sep19.dat").decode().splitlines()[1:]
    q = pd.read_csv(io.StringIO("\n".join(lines)), sep=r"\s+", header=None, names=["d", "t", "v"])
    q.index = pd.to_datetime(q.d + " " + q.t, format="%m/%d/%Y %H:%M")
    q = q.v.astype(float)
    q = q[~q.index.duplicated()].sort_index()
    rq = q.resample("h", label="right", closed="right")
    qh = rq.mean().where(rq.count() >= 3)
    lines = z.read(p + "r02_mm_utc0_1min_feb16_apr20.dat").decode().splitlines()[2:]
    r = pd.read_csv(io.StringIO("\n".join(lines)), sep=r"\s+", header=None,
                    names=["g", "year", "month", "day", "hour", "minute", "v"])
    r.index = pd.to_datetime(r[["year", "month", "day", "hour", "minute"]])
    rh = r.v.astype(float).resample("h", label="right", closed="right").sum()
    idx = pd.date_range(qh.index[0], qh.index[-1], freq="h")
    out = pd.DataFrame({"q": qh.reindex(idx), "rain": rh.reindex(idx).fillna(0.0)}, index=idx)
    out.index.name = "time"
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


LOADERS = {"koeln": load_koeln, "bellinge": load_bellinge, "dhi": load_dhi, "bellinge20": load_bellinge20,
           "fehraltorf": load_fehraltorf}
