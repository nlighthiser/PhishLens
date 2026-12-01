from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq
from pathlib import Path
import os

REPO = "phreshphish/phreshphish"
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"

OUT = Path("datasets/v4/raw/website")
OUT.mkdir(parents=True, exist_ok=True)

api = HfApi()
fs = HfFileSystem()

files = api.list_repo_files(
    REPO,
    repo_type="dataset",
    revision=REVISION
)

files = sorted([
    f for f in files
    if f.startswith("data/train-")
    and f.endswith(".parquet")
])

print("Available training shards:", len(files))

if os.getenv("FULL_DOWNLOAD") != "1":
    files = [
        files[0],
        files[len(files)//2],
        files[-1]
    ]

for filename in files:
    target = OUT / Path(filename).name

    if target.exists():
        print("Already downloaded:", target.name)
        continue

    print("Reading:", filename, flush=True)

    path = f"datasets/{REPO}@{REVISION}/{filename}"

    with fs.open(path, "rb") as file:
        parquet = pq.ParquetFile(file)

        table = parquet.read(
            columns=["sha256", "url", "label", "date"]
        )

        pq.write_table(
            table,
            target.with_suffix(".tmp")
        )

    target.with_suffix(".tmp").replace(target)

    print("Saved:", target.name,
          "Records:", table.num_rows,
          flush=True)

print("Download complete.")
