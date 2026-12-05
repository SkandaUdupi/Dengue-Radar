"""Save the current NEA dengue clusters. Run it at least weekly.

    python scripts/fetch_dengue_live.py

The feed only shows today's clusters, so past weeks exist only if you saved them.
Each file is named by the latest update date inside the data.
"""
import argparse
import json
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[1] / "Data" / "external" / "live"
URL = "https://api-open.data.gov.sg/v1/public/api/datasets/d_dbfabf16158d1b0e1c420627c0819168/poll-download"


def get(url):
    for _ in range(8):
        r = requests.get(url, timeout=60)
        if r.status_code != 429:
            r.raise_for_status()
            return r
        time.sleep(11)
    raise RuntimeError(f"Still rate limited: {url}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clusters = get(get(URL).json()["data"]["url"]).json()
    props = [f["properties"] for f in clusters["features"]]
    updated = max(x["FMEL_UPD_D"] for x in props)[:8]
    path = args.out / f"dengue_clusters_{updated}.geojson"
    if path.exists():
        print("no new update since", updated)
        return
    path.write_text(json.dumps(clusters))
    print(f"saved {path.name}: {len(props)} clusters, {sum(int(x['CASE_SIZE']) for x in props)} cases")


if __name__ == "__main__":
    main()
