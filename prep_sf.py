"""
Screaming Frog → Cannibalization Input Converter
=================================================
Transforms a Screaming Frog 'internal_all' export into the clean
URL, Text, Description format that cannibalize_cross.py expects.

Maps:  Address          -> URL
       Title 1          -> Text
       Meta Description 1 -> Description

Filters out (these can't cannibalize anything):
  - non-200 status codes (redirects, errors)
  - noindex / non-indexable pages
  - rows with an empty title

USAGE:
    python prep_sf.py internal_all.csv
    python prep_sf.py internal_all.csv -o services.csv
    python prep_sf.py blog_internal_all.csv -o blog.csv

    # keep noindex pages if you want them in the analysis:
    python prep_sf.py internal_all.csv --keep-noindex

    # drop URLs matching a pattern (e.g. strip blog pages from the main export):
    python prep_sf.py internal_all.csv --exclude /blog/ -o services.csv
"""

import argparse
import os
import sys
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Convert Screaming Frog export to cannibalization input.")
    ap.add_argument("input_csv", help="Screaming Frog internal_all export")
    ap.add_argument("-o", "--output", default=None, help="Output CSV (default: <input>_prepped.csv)")
    ap.add_argument("--keep-noindex", action="store_true", help="Keep noindex/non-indexable pages")
    ap.add_argument("--keep-non200", action="store_true", help="Keep non-200 status codes")
    ap.add_argument("--exclude", default=None, help="Drop URLs containing this substring (e.g. /blog/)")
    args = ap.parse_args()

    if not os.path.exists(args.input_csv):
        sys.exit(f"Error: file not found -> {args.input_csv}")

    if args.output is None:
        base = os.path.splitext(args.input_csv)[0]
        args.output = f"{base}_prepped.csv"

    df = pd.read_csv(args.input_csv)
    df.columns = df.columns.str.strip()

    # Verify expected SF columns exist
    needed = ["Address", "Title 1"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(
            f"Error: missing expected Screaming Frog columns: {missing}\n"
            f"Found: {list(df.columns)[:10]}..."
        )

    start = len(df)
    print(f"Loaded {start} rows.")

    # Filter: status code 200 only
    if not args.keep_non200 and "Status Code" in df.columns:
        before = len(df)
        df = df[df["Status Code"] == 200]
        dropped = before - len(df)
        if dropped:
            print(f"  Dropped {dropped} non-200 rows.")

    # Filter: indexable only
    if not args.keep_noindex and "Indexability" in df.columns:
        before = len(df)
        df = df[df["Indexability"] == "Indexable"]
        dropped = before - len(df)
        if dropped:
            print(f"  Dropped {dropped} non-indexable (noindex) rows.")

    # Filter: drop empty titles
    before = len(df)
    df = df[df["Title 1"].notna() & (df["Title 1"].astype(str).str.strip() != "")]
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} rows with empty titles.")

    # Filter: exclude URL pattern
    if args.exclude:
        before = len(df)
        df = df[~df["Address"].str.contains(args.exclude, na=False, regex=False)]
        dropped = before - len(df)
        if dropped:
            print(f"  Dropped {dropped} rows matching '{args.exclude}'.")

    # Build clean output
    out = pd.DataFrame({
        "URL": df["Address"].astype(str).str.strip(),
        "Text": df["Title 1"].astype(str).str.strip(),
    })

    if "Meta Description 1" in df.columns:
        out["Description"] = df["Meta Description 1"].fillna("").astype(str).str.strip()
    else:
        out["Description"] = ""

    # Drop any duplicate URLs (keep first)
    before = len(out)
    out = out.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
    if before - len(out):
        print(f"  Dropped {before - len(out)} duplicate URLs.")

    out.to_csv(args.output, index=False)

    desc_count = (out["Description"].str.len() > 0).sum()
    print(f"\nDone -> {args.output}")
    print(f"  {len(out)} clean rows ({desc_count} with descriptions)")


if __name__ == "__main__":
    main()
