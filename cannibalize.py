"""
Cannibalization Detector (all-in-one)
=====================================
Replaces the old five-script chain. One command, start to finish.

INPUT  : a CSV with columns  URL, Text  (and optional Description)
           Text = the page <title> (or content, your call)
OUTPUT : <input>_cannibalization.csv  (one deduplicated pair per row)
OPTIONAL: --verify  adds Claude intent classification (needs API key)
          --graph   writes an interactive HTML graph

----------------------------------------------------------------------
USAGE (the only commands you need to remember)
----------------------------------------------------------------------
    # 1. Basic run. Embeddings + keyword overlap + risk. Done.
    python cannibalize.py input_csv.csv

    # 2. Add the LLM intent check (smarter risk, costs ~$0.30-0.50)
    python cannibalize.py input_csv.csv --verify

    # 3. Add the visual graph too
    python cannibalize.py input_csv.csv --verify --graph

    # Knobs (rarely needed):
    #   --top-n 10        more candidate matches per URL (default 5)
    #   --min-score 0.65  graph: hide weak edges (default 0.50)
    #   --api-key KEY     or set ANTHROPIC_API_KEY env var

----------------------------------------------------------------------
INSTALL
----------------------------------------------------------------------
    pip install sentence-transformers pandas scikit-learn
    # only if you use --verify :  pip install anthropic
    # only if you use --graph  :  pip install pyvis networkx
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from math import ceil

import numpy as np
import pandas as pd


# ── Config ───────────────────────────────────────────────────────────────────

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "claude-haiku-4-5-20251001"
LLM_BATCH = 15
LLM_RETRIES = 3

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "our", "their",
    "what", "which", "who", "whom", "how", "when", "where", "why", "not",
    "no", "nor", "so", "if", "then", "than", "too", "very", "just", "about",
    "up", "out", "all", "also", "as", "into", "over", "after", "before",
    "between", "under", "again", "more", "most", "some", "such", "only",
    "same", "other", "each", "every", "both", "few", "many", "much",
    "best", "top", "guide", "ultimate", "everything", "know", "things",
    "here", "get", "find", "learn", "discover", "explore",
    "today", "call", "contact", "click", "visit", "read", "see",
    "offer", "offers", "offering", "offered", "provides", "providing",
    "services", "service", "company", "business", "professional",
}

RISK_COLORS = {"High": "#ef4444", "Medium": "#f59e0b",
               "Medium-Low": "#737373", "Low": "#d4d4d4"}
RISK_ORDER = {"High": 0, "Medium": 1, "Medium-Low": 2, "Low": 3}

LLM_SYSTEM = """You are an SEO intent classifier. You receive pairs of page titles (and optional meta descriptions) from the same website.

For each pair, determine:
1. The core TOPIC of each URL, a short phrase (2-5 words) describing what the page is actually about. Think "what would a user search to find this page?" Examples: "bathroom remodel cost", "walk-in tub benefits", "LP SmartSide colors".
2. Whether both pages target the SAME search intent, would Google see these as competing for the same query? Two pages about "bathroom remodel" are NOT the same intent if one answers "how much" and the other answers "how long".
3. A cannibalization risk level:
   - "High" = same topic AND same intent, these genuinely compete
   - "Medium" = same topic but different angle/intent, partial overlap
   - "Low" = related topic but clearly different intent, no real competition

Respond ONLY with a JSON array. No markdown, no backticks, no explanation. Each element:
{"pair_index": 0, "topic_a": "short phrase", "topic_b": "short phrase", "same_intent": true, "risk": "High", "reason": "one sentence"}"""


# ── Step 1: load ───────────────────────────────────────────────────────────────

def load_input(path):
    if not os.path.exists(path):
        sys.exit(f"Error: file not found -> {path}")
    try:
        df = pd.read_csv(path)
    except pd.errors.ParserError:
        # Tolerate rows with unquoted commas / ragged columns
        print("Note: malformed rows detected, skipping them.")
        df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    cols = {c.lower(): c for c in df.columns}
    url_col, text_col, desc_col = cols.get("url"), cols.get("text"), cols.get("description")
    if not url_col or not text_col:
        sys.exit(f"Error: CSV needs 'URL' and 'Text' columns. Found: {list(df.columns)}")
    rename = {url_col: "URL", text_col: "Text"}
    if desc_col:
        rename[desc_col] = "Description"
    df = df.rename(columns=rename).dropna(subset=["Text"])
    df["Text"] = df["Text"].astype(str).str.strip()
    df = df[df["Text"].str.len() > 0].reset_index(drop=True)
    if "Description" in df.columns:
        df["Description"] = df["Description"].fillna("").astype(str).str.strip()
        n = (df["Description"].str.len() > 0).sum()
        print(f"Loaded {len(df)} rows ({n} with descriptions).")
    else:
        df["Description"] = ""
        print(f"Loaded {len(df)} rows (no Description column).")
    return df


# ── Step 2: keywords ─────────────────────────────────────────────────────────

def tokenize(text):
    text = re.sub(r"[^a-z0-9\s\-]", " ", text.lower())
    return [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]

def extract_keywords(title, desc):
    tokens = tokenize(f"{title} {desc}")
    if len(tokens) <= 20:
        return set(tokens)
    return {w for w, _ in Counter(tokens).most_common(25)}


# ── Step 3: risk label ───────────────────────────────────────────────────────

def risk_label(score, overlap_n):
    if score >= 0.80 and overlap_n >= 1:
        return "High"
    if score >= 0.65 and overlap_n >= 2:
        return "Medium"
    if score >= 0.65:
        return "Medium-Low"
    if score >= 0.50 and overlap_n >= 3:
        return "Medium-Low"
    return "Low"


# ── Step 4: embeddings + pairwise similarity, emitted as dedup'd pairs ─────────

def build_pairs(df, top_n):
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    combined = []
    for _, r in df.iterrows():
        t, d = r["Text"], r["Description"]
        combined.append(f"{t}. {t}. {d}" if d else t)

    print(f"Loading model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Embedding {len(combined)} texts...")
    emb = model.encode(combined, show_progress_bar=True, batch_size=32)

    print("Computing similarity...")
    sim = cosine_similarity(emb)
    np.fill_diagonal(sim, -1)

    keywords = [extract_keywords(r["Text"], r["Description"]) for _, r in df.iterrows()]
    urls = df["URL"].tolist()

    seen = set()
    rows = []
    for i in range(len(df)):
        idxs = np.argsort(sim[i])[::-1][:top_n]
        for j in idxs:
            score = sim[i][j]
            if score <= 0:
                continue
            key = tuple(sorted([urls[i], urls[j]]))
            if key in seen:
                continue
            seen.add(key)
            overlap = sorted(keywords[i] & keywords[j])
            rows.append({
                "URL A": urls[i],
                "URL B": urls[j],
                "Overlapping Topics": ", ".join(overlap) if overlap else "-",
                "Cosine Similarity": round(float(score), 4),
                "Cannibalization Risk": risk_label(score, len(overlap)),
                "URL A Keywords": ", ".join(sorted(keywords[i])),
            })

    out = pd.DataFrame(rows)
    out["_s"] = out["Cannibalization Risk"].map(RISK_ORDER).fillna(4)
    out = out.sort_values(["_s", "Cosine Similarity"], ascending=[True, False])
    return out.drop(columns="_s").reset_index(drop=True)


# ── Step 5 (optional): LLM intent verification ─────────────────────────────────

def verify_intent(pairs, df, api_key):
    import anthropic

    title_map = {}
    for _, r in df.iterrows():
        title_map[str(r["URL"]).strip()] = {"title": r["Text"], "desc": r["Description"]}

    def slug(u):
        return u.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").title()

    pdata = []
    for _, r in pairs.iterrows():
        a, b = str(r["URL A"]).strip(), str(r["URL B"]).strip()
        ia, ib = title_map.get(a, {}), title_map.get(b, {})
        pdata.append({
            "URL A": a, "URL B": b,
            "Title A": ia.get("title", slug(a)), "Title B": ib.get("title", slug(b)),
            "Desc A": ia.get("desc", ""), "Desc B": ib.get("desc", ""),
        })

    client = anthropic.Anthropic(api_key=api_key)
    n_batches = ceil(len(pdata) / LLM_BATCH)
    print(f"Verifying {len(pdata)} pairs via {LLM_MODEL} in {n_batches} batches...")
    results = [None] * len(pdata)

    for b in range(n_batches):
        start = b * LLM_BATCH
        batch = pdata[start:start + LLM_BATCH]
        prompt = "\n".join(
            f"PAIR {i}:\n  URL A: {p['URL A']}\n  Title A: {p['Title A']}\n"
            + (f"  Description A: {p['Desc A']}\n" if p['Desc A'] else "")
            + f"  URL B: {p['URL B']}\n  Title B: {p['Title B']}\n"
            + (f"  Description B: {p['Desc B']}\n" if p['Desc B'] else "")
            for i, p in enumerate(batch)
        )
        parsed = _llm_call(client, prompt)
        for item in parsed:
            idx = item.get("pair_index", -1)
            if 0 <= idx < len(batch):
                results[start + idx] = item
        print(f"  Batch {b + 1}/{n_batches} ({(start + len(batch)) / len(pdata) * 100:.0f}%)")
        if b < n_batches - 1:
            time.sleep(0.5)

    ta, tb, si, vr, rs = [], [], [], [], []
    for i in range(len(pairs)):
        r = results[i]
        if r:
            ta.append(r.get("topic_a", "")); tb.append(r.get("topic_b", ""))
            si.append("Yes" if r.get("same_intent") else "No")
            vr.append(r.get("risk", "")); rs.append(r.get("reason", ""))
        else:
            ta.append(""); tb.append(""); si.append("Unverified")
            vr.append(str(pairs.iloc[i]["Cannibalization Risk"]))
            rs.append("API call failed, review manually")

    pairs.insert(2, "Topic A", ta)
    pairs.insert(3, "Topic B", tb)
    pairs["Same Intent"] = si
    pairs["Verified Risk"] = vr
    pairs["Reason"] = rs
    pairs["_s"] = pairs["Verified Risk"].map(RISK_ORDER).fillna(3)
    pairs = pairs.sort_values(["_s", "Cosine Similarity"], ascending=[True, False])
    return pairs.drop(columns="_s").reset_index(drop=True)


def _llm_call(client, prompt):
    import anthropic
    for attempt in range(LLM_RETRIES):
        try:
            resp = client.messages.create(
                model=LLM_MODEL, max_tokens=4096,
                system=LLM_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            return json.loads(text.strip())
        except json.JSONDecodeError:
            time.sleep(2)
        except anthropic.RateLimitError:
            time.sleep(10 * (attempt + 1))
        except anthropic.APIError:
            time.sleep(3)
    return []


# ── Step 6 (optional): graph ───────────────────────────────────────────────────

def build_graph(pairs, out_path, min_score):
    import networkx as nx
    from pyvis.network import Network

    risk_col = "Verified Risk" if "Verified Risk" in pairs.columns else "Cannibalization Risk"
    G = nx.Graph()
    for _, r in pairs.iterrows():
        score = float(r["Cosine Similarity"])
        if score < min_score:
            continue
        a, b = str(r["URL A"]), str(r["URL B"])
        G.add_edge(a, b, score=score, risk=str(r[risk_col]),
                   overlap=str(r.get("Overlapping Topics", "")))
    G.remove_nodes_from(list(nx.isolates(G)))

    clusters = {}
    for i, comp in enumerate(nx.connected_components(G)):
        for node in comp:
            clusters[node] = i
    palette = ["#6366f1", "#06b6d4", "#10b981", "#f59e0b", "#ef4444",
               "#ec4899", "#8b5cf6", "#14b8a6", "#f97316", "#84cc16"]

    def slug(u):
        p = u.rstrip("/").split("/")[-1]
        return p[:37] + "..." if len(p) > 40 else p

    net = Network(height="100vh", width="100%", bgcolor="#0a0a0a",
                  font_color="#e5e5e5", directed=False)
    net.set_options('{"physics":{"forceAtlas2Based":{"gravitationalConstant":-60,'
                    '"centralGravity":0.008,"springLength":180,"springConstant":0.06,'
                    '"damping":0.4},"solver":"forceAtlas2Based",'
                    '"stabilization":{"iterations":200}},'
                    '"interaction":{"hover":true,"tooltipDelay":50}}')
    deg = dict(G.degree())
    for node in G.nodes():
        c = palette[clusters.get(node, 0) % len(palette)]
        net.add_node(node, label=slug(node), color=c,
                     size=12 + min(deg.get(node, 0) * 4, 30),
                     font={"size": 10, "face": "monospace", "color": "#a3a3a3"})
    for u, v, d in G.edges(data=True):
        net.add_edge(u, v, color=RISK_COLORS.get(d["risk"], "#d4d4d4"),
                     width=1 + d["score"] * 5)
    net.write_html(out_path)
    print(f"Graph: {len(G.nodes())} pages, {len(G.edges())} connections -> {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="One-shot cannibalization detector.")
    ap.add_argument("input_csv", help="CSV with URL, Text, optional Description")
    ap.add_argument("-n", "--top-n", type=int, default=5,
                    help="candidate matches per URL (default 5)")
    ap.add_argument("--verify", action="store_true",
                    help="add Claude intent classification")
    ap.add_argument("--graph", action="store_true",
                    help="also write an interactive HTML graph")
    ap.add_argument("--min-score", type=float, default=0.50,
                    help="graph: hide edges below this (default 0.50)")
    ap.add_argument("--api-key", default=None,
                    help="Anthropic key (or ANTHROPIC_API_KEY env var)")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    base = os.path.splitext(args.input_csv)[0]
    out_csv = args.output or f"{base}_cannibalization.csv"

    df = load_input(args.input_csv)
    pairs = build_pairs(df, args.top_n)

    if args.verify:
        key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            sys.exit("Error: --verify needs an API key. Set ANTHROPIC_API_KEY or pass --api-key.")
        pairs = verify_intent(pairs, df, key)

    pairs.to_csv(out_csv, index=False)

    risk_col = "Verified Risk" if "Verified Risk" in pairs.columns else "Cannibalization Risk"
    counts = Counter(pairs[risk_col])
    print(f"\n{'=' * 50}")
    print(f"Done -> {out_csv}")
    print(f"  Total pairs: {len(pairs)}")
    for level in ["High", "Medium", "Medium-Low", "Low"]:
        if counts.get(level):
            print(f"  {level}: {counts[level]}")
    print('=' * 50)

    if args.graph:
        graph_path = f"{base}_graph.html"
        build_graph(pairs, graph_path, args.min_score)


if __name__ == "__main__":
    main()
