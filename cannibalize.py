"""
Cannibalization Detector (all-in-one)
=====================================
Replaces the old five-script chain. One command, start to finish.

INPUT  : a CSV with columns  URL, Text  (and optional Description)
           Text = the page <title> (or content, your call)
OUTPUT : <input>_cannibalization.csv  (one deduplicated pair per row)
OPTIONAL: --verify  adds Claude intent classification (needs API key)
          --serp    adds the live SERP referee (needs a SERP API key)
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

    # 4. Let live SERPs settle it (GSC export gives real queries per URL)
    python cannibalize.py input_csv.csv --verify --serp --gsc gsc.csv --gl uk

    # 5. Run the SERP layer on a pairs CSV you already have (no re-embedding)
    python cannibalize.py --pairs input_csv_cannibalization.csv --serp --gl uk

    # Check how many SERP calls a run needs before paying for it
    python cannibalize.py --pairs old_output.csv --serp --serp-dry-run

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
    # only if you use --serp   :  pip install httpx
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


# ── Step 5b (optional): live SERP referee ─────────────────────────────────────
#
# Embeddings and the LLM disagree a lot (on one 2,072-URL site they agreed on
# 506 of 2,921 embedding-High pairs). Neither looks at Google. This step pulls
# the live top 10 for the query each URL targets and scores the overlap.
# Final Risk precedence: SERP, then LLM, then embeddings.

EMB_COL, LLM_COL = "Cannibalization Risk", "Verified Risk"
FLAGGED = {"High", "Medium"}


def _clean(v):
    s = "" if v is None else str(v).strip()
    return "" if s.lower() in ("", "nan", "none", "-") else s


def _coarse(risk):
    """Embedding labels have an extra 'Medium-Low' band; fold it into Low
    so all three layers speak High / Medium / Low."""
    r = _clean(risk)
    return "Low" if r == "Medium-Low" else r


def pair_columns(pairs):
    """Works for both outputs: URL A / URL B (single list) and
    '<Name> URL' pairs from cannibalize_cross.py."""
    cols = list(pairs.columns)
    if "URL A" in cols and "URL B" in cols:
        url_cols = ["URL A", "URL B"]
    else:
        url_cols = [c for c in cols if c.endswith(" URL")][:2]
        if len(url_cols) != 2:
            sys.exit(f"Error: can't find the two URL columns in: {cols}")
    topic_cols = [c.replace("URL", "Topic") for c in url_cols]
    topic_cols = [c if c in cols else None for c in topic_cols]
    return url_cols, topic_cols


def load_gsc(path, exclude=None):
    """GSC export with page + query rows (API or Looker export). Returns
    {normalized page URL: its top non-branded query by clicks, then impressions}."""
    from serp import normalize_url
    g = pd.read_csv(path)
    low = {c.lower().strip(): c for c in g.columns}
    page = next((low[c] for c in ("page", "landing page", "url", "address") if c in low), None)
    query = next((low[c] for c in ("query", "queries", "top queries", "keyword") if c in low), None)
    if not page or not query:
        sys.exit(f"Error: GSC file needs page and query columns. Found: {list(g.columns)}")
    g = g.rename(columns={page: "page", query: "query"}).dropna(subset=["page", "query"])
    for c in ("clicks", "impressions"):
        src = low.get(c)
        g[c] = pd.to_numeric(g[src], errors="coerce").fillna(0) if src else 0
    if exclude:
        g = g[~g["query"].str.contains(exclude, case=False, regex=True, na=False)]
    g["key"] = g["page"].map(normalize_url)
    g = g.sort_values(["clicks", "impressions"], ascending=False).drop_duplicates("key")
    print(f"GSC: top query found for {len(g)} pages.")
    return dict(zip(g["key"], g["query"].astype(str).str.strip()))


def consensus_topics(pairs, url_cols, topic_cols):
    """The LLM labels each pair separately, so one URL can get several
    different 'topics' (on a 2,072-URL run, 98% of URLs got more than one,
    4.65 on average). Take the most frequent label per URL, shortest on ties."""
    if not all(topic_cols):
        return {}
    rows = []
    for uc, tc in zip(url_cols, topic_cols):
        sub = pairs[[uc, tc]].dropna()
        rows += [(str(u).strip(), str(t).strip().lower()) for u, t in sub.itertuples(index=False)
                 if _clean(t)]
    counts = Counter(rows)
    best = {}
    for (u, t), n in counts.items():
        cur = best.get(u)
        if cur is None or (n, -len(t)) > (cur[1], -len(cur[0])):
            best[u] = (t, n)
    return {u: t for u, (t, _) in best.items()}


def choose_query(url, topic, title, gsc):
    """What does this URL actually target? Real GSC data first. The LLM
    topic is a phrase the model wrote, so it's only the fallback."""
    from serp import normalize_url
    q = gsc.get(normalize_url(url)) if gsc else None
    if q:
        return q, "GSC"
    if _clean(topic):
        return _clean(topic), "LLM topic"
    if _clean(title):
        return _clean(title), "Title"
    slug = str(url).rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ")
    return slug, "Slug"


def serp_referee(pairs, titles, args):
    import serp as S

    url_cols, topic_cols = pair_columns(pairs)
    has_llm = LLM_COL in pairs.columns
    emb = pairs[EMB_COL].map(_coarse) if EMB_COL in pairs.columns else pd.Series([""] * len(pairs))
    llm = pairs[LLM_COL].map(_coarse) if has_llm else pd.Series([""] * len(pairs))

    if args.serp_scope == "all":
        scope = pd.Series(True, index=pairs.index)
    elif args.serp_scope == "disputed":
        if not has_llm:
            sys.exit("Error: --serp-scope disputed needs LLM verdicts (run with --verify).")
        scope = emb != llm
    else:  # flagged: any layer says High or Medium
        scope = emb.isin(FLAGGED) | llm.isin(FLAGGED)

    gsc = load_gsc(args.gsc, args.exclude_queries) if args.gsc else {}
    url_topic = consensus_topics(pairs, url_cols, topic_cols)

    # One query per URL, not per pair: the same page must be judged on the
    # same SERP every time it appears.
    url_query = {}
    for i in pairs.index[scope]:
        for c in url_cols:
            u = str(pairs.loc[i, c]).strip()
            if u not in url_query:
                url_query[u] = choose_query(u, url_topic.get(u, ""), titles.get(u, ""), gsc)

    qa, qb, sa, sb = [""] * len(pairs), [""] * len(pairs), [""] * len(pairs), [""] * len(pairs)
    for i in pairs.index[scope]:
        qa[i], sa[i] = url_query[str(pairs.loc[i, url_cols[0]]).strip()]
        qb[i], sb[i] = url_query[str(pairs.loc[i, url_cols[1]]).strip()]

    unique = {q.lower().strip() for q, _ in url_query.values() if q}
    src = Counter(s for _, s in url_query.values())
    cost = len(unique) / 1000 * S.PROVIDERS[args.provider].cost_per_1k
    print(f"\nSERP referee: {int(scope.sum())} of {len(pairs)} pairs in scope ({args.serp_scope}).")
    print(f"  URLs to look up: {len(url_query)}.  Query sources: "
          + ", ".join(f"{k} {v}" for k, v in src.most_common()))
    print(f"  Unique queries: {len(unique)}  (~${cost:.2f} on {args.provider}, cached ones are free)")
    if src.get("GSC", 0) < sum(src.values()) / 2:
        print("  Warning: under half the queries come from GSC. Pass --gsc for real queries.")
    if args.serp_dry_run:
        sys.exit(0)
    if args.serp_max and len(unique) > args.serp_max:
        sys.exit(f"Stopping: {len(unique)} queries exceeds --serp-max {args.serp_max}.")

    client = S.SerpClient(args.provider, args.gl, args.hl, args.device)
    results = {}
    for n, q in enumerate(sorted(unique), 1):
        results[q] = client.fetch(q)
        if n % max(25, len(unique) // 10) == 0 or n == len(unique):
            print(f"  {n}/{len(unique)} fetched ({client.calls} live, {client.cache_hits} cached)")

    cols = {k: [""] * len(pairs) for k in (
        "SERP Shared", "SERP Overlap", "SERP Verdict", "SERP Risk",
        "A In Own SERP", "B In Own SERP", "Shared URLs")}
    for i in pairs.index[scope]:
        la, lb = results.get(qa[i].lower().strip()), results.get(qb[i].lower().strip())
        if la is None or lb is None:
            continue  # provider failed, falls back to LLM / embeddings
        if qa[i].lower().strip() == qb[i].lower().strip():
            shared, ratio, urls = len(la), 1.0, la  # both pages target the same query
        else:
            shared, ratio, urls = S.overlap(la, lb)
        v = S.verdict(ratio, args.serp_single, args.serp_contested)
        cols["SERP Shared"][i] = shared
        cols["SERP Overlap"][i] = ratio
        cols["SERP Verdict"][i] = v
        cols["SERP Risk"][i] = S.VERDICT_RISK[v]
        na, nb = S.normalize_url(pairs.loc[i, url_cols[0]]), S.normalize_url(pairs.loc[i, url_cols[1]])
        cols["A In Own SERP"][i] = "Yes" if na in {S.normalize_url(u) for u in la} else "No"
        cols["B In Own SERP"][i] = "Yes" if nb in {S.normalize_url(u) for u in lb} else "No"
        cols["Shared URLs"][i] = " | ".join(urls)

    pairs = pairs.copy()
    pairs["Query A"], pairs["Query A Source"] = qa, sa
    pairs["Query B"], pairs["Query B Source"] = qb, sb
    for k, v in cols.items():
        pairs[k] = v

    finals = [S.final_risk(s, l, e) for s, l, e in zip(pairs["SERP Risk"], llm, emb)]
    pairs["Final Risk"] = [f[0] for f in finals]
    pairs["Decided By"] = [f[1] for f in finals]

    pairs["_s"] = pairs["Final Risk"].map(RISK_ORDER).fillna(4)
    pairs = pairs.sort_values(["_s", "Cosine Similarity"], ascending=[True, False])
    pairs = pairs.drop(columns="_s").reset_index(drop=True)

    _serp_summary(pairs, emb_col=EMB_COL, has_llm=has_llm)
    if client.errors:
        print(f"  {len(client.errors)} SERP calls failed, e.g. {client.errors[0][1][:120]}")
    return pairs


def _serp_summary(pairs, emb_col, has_llm):
    judged = pairs[pairs["SERP Risk"] != ""]
    if judged.empty:
        print("  No pairs got a SERP verdict.")
        return
    e = judged[emb_col].map(_coarse)
    s = judged["SERP Risk"]
    print(f"\n  SERP verdicts on {len(judged)} pairs: "
          + ", ".join(f"{k} {v}" for k, v in s.value_counts().items()))
    print(f"  Embeddings agree with SERP: {(e == s).mean() * 100:.0f}%")
    if has_llm:
        l = judged[LLM_COL].map(_coarse)
        print(f"  LLM agrees with SERP:        {(l == s).mean() * 100:.0f}%")
        both = e != l
        if both.any():
            sub = judged[both]
            se, sl = sub[emb_col].map(_coarse), sub[LLM_COL].map(_coarse)
            print(f"  Where embeddings and LLM disagreed ({both.sum()} pairs): "
                  f"SERP sided with embeddings {(se == sub['SERP Risk']).sum()}, "
                  f"with LLM {(sl == sub['SERP Risk']).sum()}, "
                  f"with neither {((se != sub['SERP Risk']) & (sl != sub['SERP Risk'])).sum()}")

# ── Step 6 (optional): graph ───────────────────────────────────────────────────

def build_graph(pairs, out_path, min_score):
    import networkx as nx
    from pyvis.network import Network

    risk_col = next(c for c in ("Final Risk", "Verified Risk", "Cannibalization Risk")
                    if c in pairs.columns)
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
    ap.add_argument("input_csv", nargs="?", help="CSV with URL, Text, optional Description")
    ap.add_argument("--pairs", default=None,
                    help="skip embeddings: load an existing *_cannibalization.csv")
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

    sg = ap.add_argument_group("SERP referee")
    sg.add_argument("--serp", action="store_true", help="score pairs on live top-10 overlap")
    sg.add_argument("--provider", default="prismcrawl", choices=["prismcrawl", "dataforseo"])
    sg.add_argument("--gl", default="us", help="Google country, e.g. us, uk, de (default us)")
    sg.add_argument("--hl", default="en", help="Google language (default en)")
    sg.add_argument("--device", default="desktop", choices=["desktop", "mobile"])
    sg.add_argument("--gsc", default=None,
                    help="GSC export with page + query (+ clicks, impressions)")
    sg.add_argument("--exclude-queries", default=None,
                    help="regex of branded queries to ignore, e.g. 'acme|acme ltd'")
    sg.add_argument("--serp-scope", default="flagged", choices=["flagged", "disputed", "all"],
                    help="flagged: any layer says High/Medium (default). "
                         "disputed: embeddings and LLM disagree. all: every pair.")
    sg.add_argument("--serp-single", type=float, default=0.7,
                    help="overlap ratio for 'Single intent' (default 0.7)")
    sg.add_argument("--serp-contested", type=float, default=0.4,
                    help="overlap ratio for 'Contested' (default 0.4)")
    sg.add_argument("--serp-max", type=int, default=None,
                    help="refuse to run above this many unique queries")
    sg.add_argument("--serp-dry-run", action="store_true",
                    help="count queries and cost, then stop")
    args = ap.parse_args()

    try:  # optional: read keys from a local .env
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not args.input_csv and not args.pairs:
        ap.error("give an input CSV, or --pairs with an existing output CSV")

    titles = {}
    if args.pairs:
        base = os.path.splitext(args.pairs)[0]
        out_csv = args.output or f"{base}_serp.csv"
        pairs = load_pairs(args.pairs)
    else:
        base = os.path.splitext(args.input_csv)[0]
        out_csv = args.output or f"{base}_cannibalization.csv"
        df = load_input(args.input_csv)
        titles = dict(zip(df["URL"].astype(str).str.strip(), df["Text"]))
        pairs = build_pairs(df, args.top_n)

        if args.verify:
            key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                sys.exit("Error: --verify needs an API key. Set ANTHROPIC_API_KEY or pass --api-key.")
            pairs = verify_intent(pairs, df, key)

    if args.serp:
        pairs = serp_referee(pairs, titles, args)

    pairs.to_csv(out_csv, index=False)

    risk_col = next(c for c in ("Final Risk", "Verified Risk", "Cannibalization Risk")
                    if c in pairs.columns)
    counts = Counter(pairs[risk_col])
    print(f"\n{'=' * 50}")
    print(f"Done -> {out_csv}")
    print(f"  Total pairs: {len(pairs)}  ({risk_col})")
    for level in ["High", "Medium", "Medium-Low", "Low"]:
        if counts.get(level):
            print(f"  {level}: {counts[level]}")
    print('=' * 50)

    if args.graph and "URL A" in pairs.columns:
        graph_path = f"{base}_graph.html"
        build_graph(pairs, graph_path, args.min_score)


def load_pairs(path):
    if not os.path.exists(path):
        sys.exit(f"Error: file not found -> {path}")
    pairs = pd.read_csv(path)
    if EMB_COL not in pairs.columns:
        sys.exit(f"Error: {path} has no '{EMB_COL}' column. Is it a cannibalize.py output?")
    print(f"Loaded {len(pairs)} existing pairs from {path}.")
    return pairs


if __name__ == "__main__":
    main()
