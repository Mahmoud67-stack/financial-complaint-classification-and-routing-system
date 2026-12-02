"""Stream the CFPB archive to a bounded temporary file and sample its CSV."""

import io
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from complaints import read_sample

SOURCE = "https://files.consumerfinance.gov/f/documents/CCDB_Export_18_May_2026.zip"
MAX_COMPRESSED = 30_000_000


def fetch_sample():
    with tempfile.TemporaryFile() as download:
        with urlopen(SOURCE, timeout=30) as response:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > MAX_COMPRESSED:
                raise ValueError("CFPB archive exceeds the download limit")
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > MAX_COMPRESSED:
                    raise ValueError("CFPB archive exceeds the download limit")
                download.write(block)
        with ZipFile(download) as archive:
            filename = archive.getinfo("CCDB_Export_18_May_2026.csv")
            if filename.file_size > 250_000_000:
                raise ValueError("CFPB CSV exceeds the expanded size limit")
            with archive.open(filename) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig") as csv:
                return read_sample(csv)


if __name__ == "__main__":
    print(f"Sampled {len(fetch_sample())} distinct public narratives")
