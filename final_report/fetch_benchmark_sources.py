"""Download and verify the public benchmark releases used in the report."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "output" / "datasets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = json.loads((HERE / "benchmark_sources.json").read_text())

    with TemporaryDirectory(dir=args.output) as staging:
        for source in sources:
            destination = args.output / source["path"]
            expected = source["sha256"]
            if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
                print(f"Verified cached {destination}")
                continue

            with urlopen(source["url"], timeout=120) as response:
                data = response.read()
            if source.get("gzip"):
                data = gzip.decompress(data)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {source['path']} from {source['url']}")

            temporary = Path(staging) / "download"
            temporary.write_bytes(data)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary.replace(destination)
            print(f"Downloaded and verified {destination}")


if __name__ == "__main__":
    main()
