"""Read a bounded sample from a locally downloaded CFPB complaint CSV."""

import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from itertools import islice

NARRATIVE = "Consumer complaint narrative"
REQUIRED = frozenset({NARRATIVE, "Product", "Issue", "Date received"})


@dataclass(frozen=True)
class Record:
    narrative: str
    product: str
    issue: str
    received: date


def read_sample(stream, *, max_rows=50_000, max_records=5_000):
    """Sample distinct narratives, retaining only model fields and received date."""
    if not 1 <= max_records <= max_rows <= 1_000_000:
        raise ValueError("invalid sample bounds")
    reader = csv.DictReader(stream)
    if not REQUIRED.issubset(reader.fieldnames or ()):
        raise ValueError("missing required CFPB columns")
    seen = set()
    records = []
    for row in islice(reader, max_rows):
        narrative, product, issue = (
            (row[key] or "").strip() for key in (NARRATIVE, "Product", "Issue")
        )
        if not narrative or not product or not issue:
            continue
        try:
            received = date.fromisoformat(row["Date received"] or "")
        except ValueError:
            continue
        digest = hashlib.sha256(" ".join(narrative.casefold().split()).encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        records.append(Record(narrative[:8000], product, issue, received))
        if len(records) == max_records:
            break
    if not records:
        raise ValueError("no usable complaint narratives")
    return records
