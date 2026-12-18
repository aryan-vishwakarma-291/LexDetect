"""Validation script for dataset/legal_subtype_dataset.csv."""

import argparse
from collections import Counter, defaultdict
import csv
import os
import re
import sys

REQUIRED_COLUMNS = ["doc_id", "group_id", "subtype", "text", "source_format"]

VALID_SUBTYPES = [
    "Contract / Agreement",
    "Affidavit",
    "Court Order",
    "Petition",
    "Power of Attorney",
    "Other Legal Document",
]

RECOMMENDED_SOURCE_FORMATS = {
    "pdf",
    "pdf_ocr",
    "docx",
    "txt",
    "image_ocr",
    "pasted_text",
    "public_corpus",
}

MIN_GROUPS_PER_CLASS_FOR_SPLIT = 3
RECOMMENDED_DOCS_PER_CLASS = 50


def is_example_row(row):
    """Return True if a row is clearly marked as a format-demonstration example."""
    doc_id = (row.get("doc_id") or "").strip().upper()
    text = (row.get("text") or "").strip().upper()
    return doc_id.startswith("EXAMPLE_") or text.startswith("[EXAMPLE FORMAT ONLY")


def normalize_text(text):
    """Normalize whitespace and casing for duplicate-text detection."""
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_dataset(csv_path, strict=False):
    """Validate schema, integrity, duplicates, class counts, and split readiness."""
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    errors = []
    warnings = []

    if not os.path.isfile(csv_path):
        print(f"[ERROR] Dataset file not found: {csv_path}")
        return 1

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        missing_columns = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing_columns:
            errors.append(f"Missing required column(s): {', '.join(missing_columns)}")
            _print_report(csv_path, fieldnames, [], [], Counter(), {}, set(), errors, warnings)
            return 1

        extra_columns = [col for col in fieldnames if col not in REQUIRED_COLUMNS]
        if extra_columns:
            warnings.append(f"Unexpected extra column(s): {', '.join(extra_columns)}")

        all_rows = list(reader)

    seen_doc_ids = {}
    seen_texts = {}
    example_rows = []
    real_rows = []
    category_counts = Counter()
    category_groups = defaultdict(set)
    all_groups = set()

    for line_num, row in enumerate(all_rows, start=2):
        doc_id = (row.get("doc_id") or "").strip()
        group_id = (row.get("group_id") or "").strip()
        subtype = (row.get("subtype") or "").strip()
        raw_text = row.get("text") or ""
        source_format = (row.get("source_format") or "").strip()

        if not doc_id:
            errors.append(f"Row {line_num}: Missing doc_id.")
        elif doc_id in seen_doc_ids:
            errors.append(
                f"Row {line_num}: Duplicate doc_id '{doc_id}' (first seen on row {seen_doc_ids[doc_id]})."
            )
        else:
            seen_doc_ids[doc_id] = line_num

        if not group_id:
            errors.append(f"Row {line_num} ({doc_id or 'no doc_id'}): Missing group_id.")

        if subtype == "Legal Notice":
            errors.append(
                f"Row {line_num} ({doc_id or 'no doc_id'}): Excluded subtype 'Legal Notice' found in active 6-category dataset."
            )
        elif subtype not in VALID_SUBTYPES:
            errors.append(
                f"Row {line_num} ({doc_id or 'no doc_id'}): Invalid subtype '{subtype}'."
            )

        if not raw_text.strip():
            errors.append(f"Row {line_num} ({doc_id or 'no doc_id'}): Empty document text.")
        else:
            norm = normalize_text(raw_text)
            if norm in seen_texts:
                first_row, first_id = seen_texts[norm]
                errors.append(
                    f"Row {line_num} ({doc_id or 'no doc_id'}): Duplicate document text matching row {first_row} ({first_id})."
                )
            else:
                seen_texts[norm] = (line_num, doc_id or f"row {line_num}")

        if not source_format:
            warnings.append(f"Row {line_num} ({doc_id or 'no doc_id'}): Empty source_format.")
        elif source_format not in RECOMMENDED_SOURCE_FORMATS:
            warnings.append(
                f"Row {line_num} ({doc_id or 'no doc_id'}): Non-standard source_format '{source_format}'."
            )

        if is_example_row(row):
            example_rows.append(row)
        else:
            real_rows.append(row)
            if subtype in VALID_SUBTYPES:
                category_counts[subtype] += 1
                if group_id:
                    category_groups[subtype].add(group_id)
                    all_groups.add(group_id)

    if example_rows:
        warnings.append(
            f"Found {len(example_rows)} EXAMPLE placeholder row(s). Remove all EXAMPLE_* rows before training."
        )

    insufficient_split_classes = [
        cat for cat in VALID_SUBTYPES if len(category_groups[cat]) < MIN_GROUPS_PER_CLASS_FOR_SPLIT
    ]
    below_recommended_classes = [
        cat for cat in VALID_SUBTYPES if category_counts[cat] < RECOMMENDED_DOCS_PER_CLASS
    ]

    if insufficient_split_classes:
        msg = (
            "Insufficient data for future stratified group splitting "
            f"(need >= {MIN_GROUPS_PER_CLASS_FOR_SPLIT} distinct group_id values per category). "
            f"Categories below minimum: {', '.join(insufficient_split_classes)}."
        )
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)
    elif below_recommended_classes:
        warnings.append(
            f"Categories below recommended {RECOMMENDED_DOCS_PER_CLASS} documents for ML training: "
            + ", ".join(below_recommended_classes)
        )

    _print_report(
        csv_path,
        fieldnames,
        real_rows,
        example_rows,
        category_counts,
        category_groups,
        all_groups,
        errors,
        warnings,
    )

    return 1 if errors else 0


def _print_report(
    csv_path,
    fieldnames,
    real_rows,
    example_rows,
    category_counts,
    category_groups,
    all_groups,
    errors,
    warnings,
):
    print("=== Legal Subtype Dataset Validation Report ===")
    print(f"File: {csv_path}")
    print(f"Columns: {fieldnames}")
    print(f"Real labeled rows: {len(real_rows)}")
    print(f"Overall distinct groups: {len(all_groups)}")
    print(f"Example placeholder rows: {len(example_rows)}")

    print("\nCategory distribution (real rows only):")
    for cat in VALID_SUBTYPES:
        count = category_counts.get(cat, 0)
        groups = len(category_groups.get(cat, set()))
        print(f"  - {cat:<22} | docs: {count:>4} | distinct groups: {groups:>4}")

    ready = all(
        len(category_groups.get(cat, set())) >= MIN_GROUPS_PER_CLASS_FOR_SPLIT
        for cat in VALID_SUBTYPES
    )
    print(
        f"\nStratified split readiness (>= {MIN_GROUPS_PER_CLASS_FOR_SPLIT} distinct groups/class): "
        + ("READY" if ready else "NOT READY")
    )

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  [WARN] {w}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  [ERROR] {e}")
        print("\nValidation status: FAILED")
    else:
        print("\nValidation status: PASSED (schema & integrity checks clean)")


def main():
    default_csv = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "legal_subtype_dataset.csv",
    )
    parser = argparse.ArgumentParser(description="Validate LexDetect subtype dataset CSV.")
    parser.add_argument("--path", default=default_csv, help="Path to subtype CSV file.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code if dataset is not ready for stratified splitting.",
    )
    args = parser.parse_args()
    sys.exit(validate_dataset(args.path, strict=args.strict))


if __name__ == "__main__":
    main()
