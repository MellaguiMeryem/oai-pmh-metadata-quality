"""
Metadata quality analysis for the harvested Dublin Core records.

Usage:
    python quality.py

Input:  data/ugd_raw.json, data/hal_raw.json, data/zenodo_raw.json
Output: results/*.csv (tables) and results/*.png (charts)

The metrics are defined BEFORE the analysis (see METRICS below):
  M1  Completeness per field      % of records with at least one value in each DC element
  M2  Date format consistency     % of dc:date values in ISO 8601 (full date / year-month / year) vs other
  M3  Identifier type             best persistent identifier per record: DOI > Handle > URL > none
  M4  Machine-readable license    best license info per record:
                                  CC URI > other license URI > CC text > access status only > other text > none
  M5  OAIS PDI coverage           M1-M4 mapped to the OAIS Preservation Description Information categories
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")  # no window, only save PNG files
import matplotlib.pyplot as plt
import pandas as pd

REPOS = ["ugd", "hal", "zenodo"]
LABELS = {"ugd": "UGD", "hal": "HAL", "zenodo": "Zenodo"}

DC_FIELDS = [
    "title", "creator", "subject", "description", "publisher",
    "contributor", "date", "type", "format", "identifier",
    "source", "language", "relation", "coverage", "rights",
]

# Chart colors (validated categorical palette, fixed order)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRAY = "#c8c8c8"   # for "none / other"
TEXT = "#191919"
TEXT_2 = "#666666"

os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------- loading

def load(repo):
    with open(os.path.join("data", f"{repo}_raw.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- M1 completeness

def completeness(records):
    """% of records where each DC field has at least one value."""
    n = len(records)
    return {f: round(100 * sum(1 for r in records if r.get(f)) / n, 1) for f in DC_FIELDS}


# ---------------------------------------------------------------- M2 dates

DATE_PATTERNS = [
    ("ISO full date", re.compile(r"^\d{4}-\d{2}-\d{2}(T[\d:.]+(Z|[+-]\d{2}:?\d{2})?)?$")),
    ("ISO year-month", re.compile(r"^\d{4}-\d{2}$")),
    ("ISO year only", re.compile(r"^\d{4}$")),
]
DATE_CATEGORIES = [p[0] for p in DATE_PATTERNS] + ["Not ISO 8601"]


def classify_date(value):
    for name, pattern in DATE_PATTERNS:
        if pattern.match(value.strip()):
            return name
    return "Not ISO 8601"


def date_formats(records):
    """Distribution of all dc:date values by format (in %)."""
    values = [d for r in records for d in r.get("date", [])]
    counts = {c: 0 for c in DATE_CATEGORIES}
    for v in values:
        counts[classify_date(v)] += 1
    total = len(values) or 1
    return {c: round(100 * counts[c] / total, 1) for c in DATE_CATEGORIES}, values


# ---------------------------------------------------------------- M3 identifiers

DOI_RE = re.compile(r"(doi\.org/|doi:|/doi/)?\b10\.\d{4,9}/\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(hdl\.handle\.net/|^hdl:|info:hdl/)", re.IGNORECASE)
URL_RE = re.compile(r"^https?://", re.IGNORECASE)
ID_CATEGORIES = ["DOI", "Handle", "URL only", "No resolvable identifier"]


def identifier_type(record):
    """Best identifier found in dc:identifier and dc:relation."""
    values = record.get("identifier", []) + record.get("relation", [])
    values = [v for v in values if not v.lower().startswith("oai:")]  # OAI ids are not PIDs
    if any(DOI_RE.search(v) for v in values):
        return "DOI"
    if any(HANDLE_RE.search(v) for v in values):
        return "Handle"
    if any(URL_RE.match(v) for v in values):
        return "URL only"
    return "No resolvable identifier"


# ---------------------------------------------------------------- M4 licenses

ACCESS_RE = re.compile(r"info:eu-repo/semantics/(open|closed|embargoed|restricted)Access", re.IGNORECASE)
CC_TEXT_RE = re.compile(r"(creative\s*commons|\bCC[ -]?(BY|0|ZERO)\b|public\s*domain)", re.IGNORECASE)
LICENSE_CATEGORIES = ["CC URI", "Other license URI", "CC text only", "Access status only",
                      "Other text", "No rights info"]


def license_type(record):
    rights = record.get("rights", [])
    if not rights:
        return "No rights info"
    if any("creativecommons.org/" in r.lower() for r in rights):
        return "CC URI"
    if any(URL_RE.match(r) for r in rights):
        # machine-readable but not an open license, e.g. https://about.hal.science/hal-authorisation-v1/
        return "Other license URI"
    if any(CC_TEXT_RE.search(r) for r in rights):
        return "CC text only"
    if all(ACCESS_RE.search(r) for r in rights):
        return "Access status only"   # e.g. only "info:eu-repo/semantics/openAccess"
    return "Other text"               # e.g. "Other (Open)", "All rights reserved"


def distribution(records, func, categories):
    n = len(records)
    counts = {c: 0 for c in categories}
    for r in records:
        counts[func(r)] += 1
    return {c: round(100 * counts[c] / n, 1) for c in categories}


# ---------------------------------------------------------------- M5 OAIS PDI mapping

# Which Dublin Core evidence can say something about each PDI category.
PDI_MAPPING = [
    ("Reference", "Persistent identifier (DOI or Handle) in dc:identifier / dc:relation",
     "Partly", "DC can carry identifiers, but not their persistence guarantees"),
    ("Provenance", "dc:creator + dc:publisher + dc:date all present",
     "Partly", "Only who/when created; no custody history or preservation events (needs PREMIS)"),
    ("Context", "dc:relation or dc:source present",
     "Partly", "Links to related resources only; no structured context"),
    ("Fixity", "None (no checksum element in DC)",
     "No", "Checksums are not exposed in oai_dc; requires PREMIS/METS"),
    ("Access Rights", "Machine-readable license (CC URI) in dc:rights",
     "Partly", "Free text is common; only URIs are machine-actionable"),
]


def pdi_scores(records):
    n = len(records)
    pid = sum(1 for r in records if identifier_type(r) in ("DOI", "Handle"))
    prov = sum(1 for r in records if r.get("creator") and r.get("publisher") and r.get("date"))
    ctx = sum(1 for r in records if r.get("relation") or r.get("source"))
    lic = sum(1 for r in records if license_type(r) == "CC URI")
    return {
        "Reference": round(100 * pid / n, 1),
        "Provenance": round(100 * prov / n, 1),
        "Context": round(100 * ctx / n, 1),
        "Fixity": None,  # cannot be assessed from Dublin Core
        "Access Rights": round(100 * lic / n, 1),
    }


# ---------------------------------------------------------------- charts

def style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=TEXT_2, length=0)


def chart_completeness(df):
    """Heatmap: fields (rows) x repositories (columns), value printed in each cell."""
    fig, ax = plt.subplots(figsize=(6, 7.5))
    data = df[[LABELS[r] for r in REPOS]]
    im = ax.imshow(data.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(data.columns)), data.columns, color=TEXT)
    ax.set_yticks(range(len(data.index)), [f"dc:{f}" for f in data.index], color=TEXT)
    ax.xaxis.tick_top()
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                    color="white" if v > 60 else TEXT, fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("M1 – Completeness per Dublin Core field\n(% of records with a value)",
                 color=TEXT, fontsize=11, pad=30, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig("results/m1_completeness.png", dpi=200)
    plt.close(fig)


def chart_stacked(df, categories, title, filename):
    """100% stacked horizontal bars, one bar per repository, labels on segments."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = COLORS[:len(categories) - 1] + [GRAY]  # last category = "none/other" in gray
    names = [LABELS[r] for r in REPOS][::-1]  # UGD on top
    left = [0.0] * len(names)
    for cat, color in zip(categories, colors):
        values = [df.loc[n, cat] for n in names]
        ax.barh(names, values, left=left, color=color, edgecolor="white",
                linewidth=2, height=0.6, label=cat)
        for i, v in enumerate(values):
            if v >= 7:  # only label segments wide enough to read
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        color=TEXT, fontsize=9)
        left = [l + v for l, v in zip(left, values)]
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of records" if "date" not in filename else "% of date values", color=TEXT_2)
    style_axes(ax)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(ncol=len(categories), loc="upper center", bbox_to_anchor=(0.5, -0.3),
              frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(f"results/{filename}", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    data = {r: load(r) for r in REPOS}
    for r in REPOS:
        print(f"{LABELS[r]}: {len(data[r])} records loaded")

    # M1
    m1 = pd.DataFrame({LABELS[r]: completeness(data[r]) for r in REPOS})
    m1.index.name = "field"
    m1.to_csv("results/m1_completeness.csv")

    # M2 (+ save examples of non-ISO dates, useful for the report)
    m2_rows, bad_dates = {}, []
    for r in REPOS:
        dist, values = date_formats(data[r])
        m2_rows[LABELS[r]] = dist
        bad_dates += [(LABELS[r], v) for v in values if classify_date(v) == "Not ISO 8601"]
    m2 = pd.DataFrame(m2_rows).T
    m2.to_csv("results/m2_date_formats.csv")
    pd.DataFrame(bad_dates, columns=["repository", "date_value"]).to_csv(
        "results/m2_non_iso_examples.csv", index=False)

    # M3
    m3 = pd.DataFrame({LABELS[r]: distribution(data[r], identifier_type, ID_CATEGORIES) for r in REPOS}).T
    m3.to_csv("results/m3_identifiers.csv")

    # M4
    m4 = pd.DataFrame({LABELS[r]: distribution(data[r], license_type, LICENSE_CATEGORIES) for r in REPOS}).T
    m4.to_csv("results/m4_licenses.csv")

    # M5
    m5 = pd.DataFrame({LABELS[r]: pdi_scores(data[r]) for r in REPOS})
    mapping = pd.DataFrame(PDI_MAPPING, columns=["PDI category", "Dublin Core evidence",
                                                 "Assessable from DC?", "Limitation"]).set_index("PDI category")
    m5 = mapping.join(m5)
    m5.to_csv("results/m5_oais_pdi.csv")

    # Charts
    chart_completeness(m1)
    chart_stacked(m2, DATE_CATEGORIES, "M2 – Date formats (ISO 8601)", "m2_date_formats.png")
    chart_stacked(m3, ID_CATEGORIES, "M3 – Best identifier per record", "m3_identifiers.png")
    chart_stacked(m4, LICENSE_CATEGORIES, "M4 – License information in dc:rights", "m4_licenses.png")

    # Short summary in the terminal
    pd.set_option("display.width", 140)
    print("\nM1 completeness (%):\n", m1.T.round(0).astype(int).to_string())
    print("\nM2 date formats (%):\n", m2.to_string())
    print("\nM3 identifiers (%):\n", m3.to_string())
    print("\nM4 licenses (%):\n", m4.to_string())
    print("\nM5 OAIS PDI coverage (%):\n", m5[[LABELS[r] for r in REPOS]].to_string())
    print("\nAll tables and charts saved in the 'results' folder.")


if __name__ == "__main__":
    main()
