import csv
from io import StringIO

from apex_mm.accounts.midpoint import FILL_FIELDS, QUOTE_FIELDS


def read_csv(data: bytes, *, quotes: bool = False) -> list[dict]:
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    required = QUOTE_FIELDS if quotes else FILL_FIELDS
    missing = set(required).difference(reader.fieldnames or ())
    if missing:
        raise ValueError("missing CSV columns: " + ", ".join(sorted(missing)))
    rows = []
    for r in reader:
        if None in r:
            raise ValueError("CSV row has more fields than the header")
        # Only retain the specified fields. Uploaded rows cannot supply calculated metrics.
        row = {k: r[k] for k in required}
        if not quotes:
            row["basis"] = "fill"
        rows.append(row)
    return rows
