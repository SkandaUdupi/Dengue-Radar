"""Save the current NEA dengue clusters. Run it at least weekly.

    python scripts/fetch_dengue_live.py

The feed only shows today's clusters, so past weeks exist only if you saved them.
Each file is named by the latest update date inside the data. When there are no active clusters,
an empty snapshot is still saved, named by today's date, so that week counts as 0 cases, not missing.
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[1] / "Data" / "external" / "live"
API = "https://api-open.data.gov.sg/v1/public/api/datasets"
DATASET = "d_dbfabf16158d1b0e1c420627c0819168"
SGT = dt.timezone(dt.timedelta(hours=8))


def get(url, tries=8):
    """GET, retrying on rate limits, server errors and dropped connections."""
    for attempt in range(tries):
        try:
            r = requests.get(url, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(11)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"Gave up after {tries} tries: {url}")


def download_url():
    """A temporary download link. If data.gov.sg has none ready, ask it to prepare one and poll again."""
    for _ in range(30):
        url = (get(f"{API}/{DATASET}/poll-download").json().get("data") or {}).get("url")
        if url:
            return url
        get(f"{API}/{DATASET}/initiate-download")
        time.sleep(11)
    raise RuntimeError(f"No download link for {DATASET}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clusters = get(download_url()).json()
    props = [f["properties"] for f in clusters["features"]]
    if props:
        updated = max(x["FMEL_UPD_D"] for x in props)[:8]
    else:   # no active clusters anywhere: an empty snapshot is a real observation of 0 cases
        updated = dt.datetime.now(SGT).strftime("%Y%m%d")
    path = args.out / f"dengue_clusters_{updated}.geojson"
    if path.exists():
        print("no new update since", updated)
        return
    path.write_text(json.dumps(clusters))
    print(f"saved {path.name}: {len(props)} clusters, {sum(int(x['CASE_SIZE']) for x in props)} cases")


if __name__ == "__main__":
    main()
