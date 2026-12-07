"""Fetch rainfall and air temperature from data.gov.sg and save daily values per station.

Examples:
    python scripts/fetch_weather_api.py                      # last 56 full days
    python scripts/fetch_weather_api.py --start 2026-11-01 --end 2026-11-07

Optional: set DATAGOV_API_KEY for a higher rate limit.
Temperature has about 58 pages per day, so long ranges are slow. Use
download_history.py for past years.
"""
import argparse
import datetime as dt
import os
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api-open.data.gov.sg/v2/real-time/api"
OUT = Path(__file__).resolve().parents[1] / "Data" / "external" / "live"
SGT = dt.timezone(dt.timedelta(hours=8))

session = requests.Session()
if os.getenv("DATAGOV_API_KEY"):
    session.headers["x-api-key"] = os.environ["DATAGOV_API_KEY"]


def get_page(endpoint, params):
    """One API page, waiting and retrying on rate limits and server errors."""
    for attempt in range(8):
        try:
            r = session.get(f"{BASE}/{endpoint}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:  # no data for this date
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(11)
            continue
        r.raise_for_status()
        return r.json()["data"]
    raise RuntimeError(f"Gave up on {endpoint} {params}")


def fetch_day(endpoint, day):
    """All readings for one day: one row per station per timestamp."""
    params, rows, stations = {"date": day.isoformat()}, [], {}
    while True:
        data = get_page(endpoint, params)
        if data is None:
            break
        for s in data["stations"]:
            stations[s["id"]] = (s["name"], s["location"]["latitude"], s["location"]["longitude"])
        for reading in data["readings"]:
            for item in reading["data"]:
                rows.append((reading["timestamp"], item["stationId"], item["value"]))
        token = data.get("paginationToken")
        if not token:
            break
        params["paginationToken"] = token
    df = pd.DataFrame(rows, columns=["timestamp", "station_id", "value"])
    return df.drop_duplicates(["timestamp", "station_id"]), stations


def daily_summary(day):
    rain, rain_st = fetch_day("rainfall", day)
    temp, temp_st = fetch_day("air-temperature", day)
    # Hours with at least one reading: notebook 03 needs 20 of them for a valid station-day.
    for df in (rain, temp):
        df["hour"] = df["timestamp"].astype(str).str[11:13]
    r = rain.groupby("station_id").agg(rain_mm=("value", "sum"), rain_readings=("value", "count"),
                                       rain_hours=("hour", "nunique"))
    t = temp.groupby("station_id").agg(
        temp_mean=("value", "mean"), temp_max=("value", "max"), temp_min=("value", "min"),
        temp_readings=("value", "count"), temp_hours=("hour", "nunique"))
    out = r.join(t, how="outer")
    if out.empty:
        return out
    stations = {**rain_st, **temp_st}
    meta = pd.DataFrame.from_dict(stations, orient="index", columns=["station_name", "lat", "lon"])
    out = out.join(meta)
    out.index.name = "station_id"
    out = out.reset_index()
    out.insert(0, "date", day.isoformat())
    return out


def main():
    yesterday = dt.datetime.now(SGT).date() - dt.timedelta(days=1)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=dt.date.fromisoformat, default=yesterday - dt.timedelta(days=55))
    p.add_argument("--end", type=dt.date.fromisoformat, default=yesterday)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    day = args.start
    while day <= args.end:
        path = args.out / f"weather_{day}.csv"
        if path.exists():
            print(day, "already saved")
        else:
            df = daily_summary(day)
            if df.empty:
                print(day, "no data")
            else:
                # Today is still incomplete, so never cache it as a finished day.
                if day > yesterday:
                    path = args.out / f"weather_{day}_partial.csv"
                df.to_csv(path, index=False)
                print(day, f"{len(df)} stations saved")
        day += dt.timedelta(days=1)


if __name__ == "__main__":
    main()
