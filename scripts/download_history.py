"""Download the historical datasets into Data/external/. Existing files are skipped.

    python scripts/download_history.py core          # dengue archive, boundaries, MOH counts
    python scripts/download_history.py rainfall      # 2016-2019 (about 3 GB)
    python scripts/download_history.py rainfall --years 2017 2018 2019 2020   # what training needs
    python scripts/download_history.py temperature   # 2016-2020 (about 6.5 GB)
"""
import argparse
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[1] / "Data" / "external"
API = "https://api-open.data.gov.sg/v1/public/api/datasets"

CORE = {
    "planning_areas.geojson": "d_4765db0e87b9c86336792efe8a1f7a66",
    "moh_weekly_bulletin.csv": "d_ca168b2cb763640d72c4600a68f9909e",
}
RAINFALL = {  # 2020-2024 are only downloaded when asked for with --years
    2016: "d_79a6f0fb898996d415b207bb26ed0fa6",
    2017: "d_1990a5a1aeaf3dd243cf4dae294a61c4",
    2018: "d_024fb501ce7092b71bb713eaf54fa7eb",
    2019: "d_61995f092320e7155b7528050880b502",
    2020: "d_9e7de44094f876f6804b8b5bcee45c81",
    2021: "d_3b41598f74f1f11fc3430348fea51af5",
    2022: "d_42d64cc6c176ace1c52fbb40b9ede302",
    2023: "d_f864cc30d58b467db83659ad17c737bf",
    2024: "d_a0b69d3e02576a1fd0ab673e71f83507",
}
TEMPERATURE = {
    2016: "d_2b359912668f5f55fde28254e9c9092d",
    2017: "d_320fc57e7871bd0cd7a713f0f6f2f89e",
    2018: "d_ef585339f3f57862d6cf13edd5a628c1",
    2019: "d_6a384c5f4d719f33619563b27091b8fb",
    2020: "d_10d453bc02d1a41daf6373b96b1929e4",
}


def download_url(dataset_id):
    """Ask data.gov.sg for a temporary download link."""
    for _ in range(30):
        r = requests.get(f"{API}/{dataset_id}/poll-download", timeout=30)
        if r.status_code != 429:
            r.raise_for_status()
            url = r.json().get("data", {}).get("url")
            if url:
                return url
            requests.get(f"{API}/{dataset_id}/initiate-download", timeout=30)
        time.sleep(11)
    raise RuntimeError(f"No download link for {dataset_id}")


def save(url, path):
    if path.exists():
        print("skip", path.name)
        return
    part = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.rename(path)
    print("saved", path.name, f"{path.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["core", "rainfall", "temperature"])
    p.add_argument("--years", type=int, nargs="*", help="limit rainfall/temperature to these years")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.what == "core":
        save("https://outbreak.sgcharts.com/sgcharts.zip", args.out / "sgcharts.zip")
        files = CORE
    else:
        table = RAINFALL if args.what == "rainfall" else TEMPERATURE
        years = args.years or [y for y in table if args.what == "temperature" or y <= 2019]
        files = {f"{args.what}_{y}.csv": table[y] for y in years if y in table}

    for name, dataset_id in files.items():
        if (args.out / name).exists():
            print("skip", name)
            continue
        save(download_url(dataset_id), args.out / name)
        time.sleep(3)


if __name__ == "__main__":
    main()
