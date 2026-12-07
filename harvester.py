"""
OAI-PMH harvester for Dublin Core metadata (prototype).

Usage:
    python harvester.py <repository> <number_of_records>

Examples:
    python harvester.py ugd 20
    python harvester.py hal 300
    python harvester.py zenodo 300
    python harvester.py ugd 300 2023-01-01 2024-12-31   (with a date range)

The records are saved in data/<repository>_raw.json
"""

import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import requests

# The 3 repositories (base URLs checked with verb=Identify)
REPOSITORIES = {
    "ugd": "https://eprints.ugd.edu.mk/cgi/oai2",
    "hal": "https://api.archives-ouvertes.fr/oai/hal/",
    "zenodo": "https://zenodo.org/oai2d",
}

# XML namespaces used in OAI-PMH responses
NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "oai_dc": "http://www.openarchives.org/OAI/2.0/oai_dc/",
    "dc": "http://purl.org/dc/elements/1.1/",
}

# The 15 Dublin Core elements
DC_FIELDS = [
    "title", "creator", "subject", "description", "publisher",
    "contributor", "date", "type", "format", "identifier",
    "source", "language", "relation", "coverage", "rights",
]

HEADERS = {"User-Agent": "UGD-student-OAI-harvester/0.1 (academic project)"}


class OAIError(Exception):
    """Raised when the repository returns an OAI-PMH error or bad data."""


def fetch(base_url, params, max_retries=5):
    """Send one OAI-PMH request and return the parsed XML.
    Retries on network errors and on HTTP 429/503 (server busy)."""
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(base_url, params=params, headers=HEADERS, timeout=60)
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  Network error ({e.__class__.__name__}), retry {attempt}/{max_retries}...")
            time.sleep(5 * attempt)
            continue

        # Server says "wait and try again"
        if response.status_code in (429, 503):
            try:
                wait = int(response.headers.get("Retry-After", 10))
            except ValueError:
                wait = 10
            print(f"  HTTP {response.status_code}, waiting {wait}s (retry {attempt}/{max_retries})...")
            time.sleep(wait)
            continue

        response.raise_for_status()

        try:
            return ET.fromstring(response.content)
        except ET.ParseError as e:
            raise OAIError(f"Invalid XML received: {e}")

    raise OAIError("Too many failed attempts, giving up.")


def parse_record(record):
    """Convert one <record> element into a Python dict.
    Returns None for deleted records."""
    header = record.find("oai:header", NS)
    if header.get("status") == "deleted":
        return None

    row = {
        "oai_identifier": header.findtext("oai:identifier", namespaces=NS),
        "datestamp": header.findtext("oai:datestamp", namespaces=NS),
        "sets": [s.text for s in header.findall("oai:setSpec", NS)],
    }

    dc = record.find("oai:metadata/oai_dc:dc", NS)
    for field in DC_FIELDS:
        values = []
        if dc is not None:
            for element in dc.findall(f"dc:{field}", NS):
                if element.text and element.text.strip():
                    values.append(element.text.strip())
        row[field] = values  # always a list (a field can repeat)
    return row


def harvest(base_url, max_records=300, set_spec=None, from_date=None, until_date=None):
    """Harvest up to max_records Dublin Core records.
    Follows resumptionToken paging and handles OAI-PMH errors."""
    params = {"verb": "ListRecords", "metadataPrefix": "oai_dc"}
    if set_spec:
        params["set"] = set_spec
    if from_date:
        params["from"] = from_date
    if until_date:
        params["until"] = until_date

    records = []
    page = 1
    while True:
        print(f"  Page {page}...")
        root = fetch(base_url, params)

        # OAI-PMH errors come inside the XML (with HTTP 200)
        error = root.find("oai:error", NS)
        if error is not None:
            code = error.get("code")
            if code == "noRecordsMatch":
                print("  No records match these criteria.")
                break
            raise OAIError(f"OAI-PMH error '{code}': {(error.text or '').strip()}")

        list_records = root.find("oai:ListRecords", NS)
        if list_records is None:
            raise OAIError("Response has no <ListRecords> element.")

        for record in list_records.findall("oai:record", NS):
            row = parse_record(record)
            if row is not None:
                records.append(row)
            if len(records) >= max_records:
                return records

        # Paging: is there a next page?
        token = list_records.find("oai:resumptionToken", NS)
        if token is None or not (token.text or "").strip():
            break  # last page
        # With a token, OAI-PMH allows ONLY verb + resumptionToken
        params = {"verb": "ListRecords", "resumptionToken": token.text.strip()}
        page += 1
        time.sleep(1)  # be polite with the server

    return records


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in REPOSITORIES:
        print("Usage: python harvester.py <ugd|hal|zenodo> <number_of_records> [from YYYY-MM-DD] [until YYYY-MM-DD]")
        sys.exit(1)

    name = sys.argv[1]
    max_records = int(sys.argv[2])
    # Optional date range (OAI-PMH datestamp = date the record was added/modified).
    # Day format YYYY-MM-DD works for all 3 repositories.
    from_date = sys.argv[3] if len(sys.argv) > 3 else None
    until_date = sys.argv[4] if len(sys.argv) > 4 else None

    print(f"Harvesting {max_records} records from {name.upper()} "
          f"(from={from_date}, until={until_date})...")
    records = harvest(REPOSITORIES[name], max_records=max_records,
                      from_date=from_date, until_date=until_date)

    os.makedirs("data", exist_ok=True)
    output = os.path.join("data", f"{name}_raw.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    # Save the harvest parameters (needed to describe the sample in the report)
    info = {
        "repository": name,
        "base_url": REPOSITORIES[name],
        "metadata_prefix": "oai_dc",
        "requested_records": max_records,
        "harvested_records": len(records),
        "from": from_date,
        "until": until_date,
        "harvest_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join("data", f"{name}_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Done: {len(records)} records saved in {output}")
    if records:
        first = records[0]
        print("\nExample (first record):")
        print("  title:     ", first["title"][:1])
        print("  creator:   ", first["creator"][:2])
        print("  date:      ", first["date"])
        print("  identifier:", first["identifier"][:3])
        print("  rights:    ", first["rights"])


if __name__ == "__main__":
    main()
