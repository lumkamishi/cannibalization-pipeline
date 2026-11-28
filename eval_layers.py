"""
Check the layers against a human.

Three layers vote on every pair (embeddings, LLM, SERP). This script pulls a
sample where they disagree, you label it by hand, and it scores each layer
against your labels. That's how you find out which layer to trust, instead
of assuming the newest one is right.

    # 1. Sample 30 disputed pairs into a sheet you fill in
    python eval_layers.py sample output_serp.csv -n 30

    # 2. Open eval_sheet.csv, fill 'Human Label' with High / Medium / Low
    #    (H / M / L works), optionally add Notes

    # 3. Score
    python eval_layers.py score eval_sheet.csv

Labelling rule of thumb: High = one of these pages should be merged into
the other. Medium = same topic, different angle, worth differentiating.
Low = both should stay live as they are.
"""

import argparse
import sys

import pandas as pd

LAYERS = {
    "Embeddings": "Cannibalization Risk",
    "LLM": "Verified Risk",
    "SERP": "SERP Risk",
    "Final": "Final Risk",
}
LABELS = {"h": "High", "high": "High", "m": "Medium", "medium": "Medium",
          "l": "Low", "low": "Low", "medium-low": "Low"}


def norm(v):
    s = "" if pd.isna(v) else str(v).strip().lower()
    return LABELS.get(s, "")


def disagreement(row):
    votes = {k: norm(row.get(c)) for k, c in LAYERS.items() if k != "Final" and c in row}
    votes = {k: v for k, v in votes.items() if v}
    if len(set(votes.values())) <= 1:
        return "All agree"
    if votes.get("SERP") and votes["SERP"] == votes.get("Embeddings"):
        return "SERP + Embeddings vs LLM"
    if votes.get("SERP") and votes["SERP"] == votes.get("LLM"):
        return "SERP + LLM vs Embeddings"
    return "All differ"


def cmd_sample(args):
    d = pd.read_csv(args.csv)
    if "SERP Risk" not in d.columns:
        sys.exit("Run cannibalize.py with --serp first; no 'SERP Risk' column found.")
    d = d[d["SERP Risk"].map(norm) != ""].copy()
    d["Disagreement"] = d.apply(disagreement, axis=1)
    pool = d[d["Disagreement"] != "All agree"]
    if pool.empty:
        sys.exit("No disagreements to sample. The layers agree on every judged pair.")

    # Even split across disagreement types so one type can't dominate the score
    groups = list(pool.groupby("Disagreement"))
    per = max(1, args.n // len(groups))
    picks = [g.sample(min(len(g), per), random_state=args.seed) for _, g in groups]
    sheet = pd.concat(picks)
    if len(sheet) < args.n:
        rest = pool.drop(sheet.index)
        sheet = pd.concat([sheet, rest.sample(min(len(rest), args.n - len(sheet)),
                                              random_state=args.seed)])

    url_cols = [c for c in sheet.columns if c == "URL A" or c == "URL B" or c.endswith(" URL")][:2]
    keep = url_cols + [c for c in ("Query A", "Query B", "Cosine Similarity", "SERP Shared",
                                   "Shared URLs", "Reason") if c in sheet.columns]
    keep += [c for c in LAYERS.values() if c in sheet.columns] + ["Disagreement"]
    sheet = sheet[keep].copy()
    sheet["Human Label"] = ""
    sheet["Notes"] = ""
    sheet.to_csv(args.out, index=False)
    print(f"Wrote {len(sheet)} pairs to {args.out}")
    print(sheet["Disagreement"].value_counts().to_string())


def cmd_score(args):
    d = pd.read_csv(args.csv)
    d["_h"] = d["Human Label"].map(norm)
    d = d[d["_h"] != ""]
    if d.empty:
        sys.exit("No rows have a Human Label yet.")

    lines = [f"Scored against {len(d)} hand-labelled pairs where the layers disagreed.", "",
             "| Layer | Exact match | Merge call right* |", "|---|---|---|"]
    human_merge = d["_h"] == "High"
    for name, col in LAYERS.items():
        if col not in d.columns:
            continue
        pred = d[col].map(norm)
        exact = (pred == d["_h"]).mean() * 100
        merge = ((pred == "High") == human_merge).mean() * 100
        lines.append(f"| {name} | {exact:.0f}% | {merge:.0f}% |")
    lines += ["", "*Merge call: did the layer say High exactly when the human said High.", ""]

    if "Disagreement" in d.columns:
        lines += ["| Disagreement type | Pairs | SERP right | LLM right | Embeddings right |",
                  "|---|---|---|---|---|"]
        for t, g in d.groupby("Disagreement"):
            r = {k: (g[c].map(norm) == g["_h"]).sum() for k, c in LAYERS.items() if c in g}
            lines.append(f"| {t} | {len(g)} | {r.get('SERP', 0)} | {r.get('LLM', 0)} | "
                         f"{r.get('Embeddings', 0)} |")

    wrong = d[d[LAYERS["Final"]].map(norm) != d["_h"]] if LAYERS["Final"] in d else d.iloc[0:0]
    if len(wrong):
        lines += ["", f"Final Risk was wrong on {len(wrong)} pairs. Read these before trusting it:"]
        q = [c for c in ("Query A", "Query B") if c in wrong.columns]
        for _, r in wrong.head(10).iterrows():
            qs = " vs ".join(str(r[c]) for c in q) if q else ""
            note = f" ({r['Notes']})" if "Notes" in r and pd.notna(r["Notes"]) and r["Notes"] else ""
            lines.append(f"- {qs}: final {r[LAYERS['Final']]}, human {r['_h']}{note}")

    report = "\n".join(lines)
    print(report)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved to {args.out} (paste it into the PR description).")


def main():
    ap = argparse.ArgumentParser(description="Score embeddings, LLM and SERP layers against hand labels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write a labelling sheet of disputed pairs")
    s.add_argument("csv")
    s.add_argument("-n", type=int, default=30)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("-o", "--out", default="eval_sheet.csv")
    s.set_defaults(fn=cmd_sample)
    c = sub.add_parser("score", help="score each layer against your labels")
    c.add_argument("csv")
    c.add_argument("-o", "--out", default="eval_summary.md")
    c.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
