import json
from pathlib import Path

import duckdb
import requests


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = (
    ROOT / "datasets/raw/urls/phreshphish"
)

REPOSITORY = "phreshphish/phreshphish"

API = (
    "https://huggingface.co/api/datasets/"
    + REPOSITORY
)


def main():
    print("PHISHLENS PHRESHPHISH DOWNLOAD")
    print("=" * 60)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    response = requests.get(
        API,
        timeout=60,
    )

    response.raise_for_status()

    revision = response.json()["sha"]

    print("Dataset revision:", revision)

    connection = duckdb.connect()

    connection.execute("SET threads = 4")
    connection.execute("SET memory_limit = '2GB'")

    connection.execute("INSTALL httpfs")
    connection.execute("LOAD httpfs")

    report = {
        "repository": REPOSITORY,
        "revision": revision,
        "downloaded_columns": [
            "url",
            "label",
            "date",
        ],
        "partitions": {},
    }

    try:
        for split in ["train", "test"]:

            print("\nDownloading:", split)

            remote = (
                f"hf://datasets/{REPOSITORY}"
                f"@{revision}/data/{split}-*.parquet"
            )

            df = connection.execute(
                """
                SELECT
                    url,
                    label,
                    date
                FROM read_parquet(?)
                """,
                [remote],
            ).fetchdf()

            if df.empty:
                raise ValueError(
                    "Downloaded partition is empty."
                )

            destination = (
                OUTPUT / f"{split}.csv"
            )

            temporary = (
                OUTPUT / f"{split}.partial.csv"
            )

            df.to_csv(
                temporary,
                index=False,
            )

            temporary.replace(destination)

            counts = {
                str(key): int(value)
                for key, value in
                df["label"].value_counts().items()
            }

            report["partitions"][split] = {
                "records": len(df),
                "labels": counts,
                "file_size_bytes": (
                    destination.stat().st_size
                ),
            }

            print("Records:", len(df))
            print("Labels:", counts)
            print("Saved:", destination.name)

    finally:
        connection.close()

    (OUTPUT / "download_summary.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nDOWNLOAD COMPLETE")


if __name__ == "__main__":
    main()
