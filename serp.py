"""
SERP referee for cannibalization pairs.

Embeddings say two pages look alike. The LLM says whether it thinks they
share intent. Neither one looks at Google. This module does: it pulls the
live top 10 for the query each page targets and measures how many ranking
URLs the two SERPs share. If Google serves the same pages for both queries,
it treats them as one intent, and two URLs on your site targeting them
compete.

Providers
    prismcrawl  (default)  env PRISMCRAWL_API_KEY
    dataforseo              env DATAFORSEO_LOGIN, DATAFORSEO_PASSWORD

Every SERP is cached on disk, keyed by provider, query, country, language
and device, so re-runs and the eval step cost nothing.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

DEPTH = 10

# Overlap thresholds, as a share of the top 10. One rule, used everywhere:
# the CLI, the eval script, the blog post and the free checker.
SINGLE_INTENT = 0.7   # 7+ shared URLs: consolidate and 301
CONTESTED = 0.4       # 4-6 shared: review, differentiate
                      # 0-3 shared: distinct intents, keep both

VERDICT_RISK = {"Single intent": "High", "Contested": "Medium", "Distinct": "Low"}

_TRACKING = re.compile(r"^(utm_|gclid$|fbclid$|msclkid$|srsltid$|ved$|ei$|sa$)", re.I)


# ── URL normalization ────────────────────────────────────────────────────────

def normalize_url(url: str) -> str:
    """Comparable form of a result URL: lowercase host without www, no
    scheme, no fragment, no tracking params, no trailing slash."""
    if not url:
        return ""
    url = str(url).strip()
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    query = urlencode(sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _TRACKING.match(k)
    ))
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("", host, path, query, "")).lstrip("/")


# ── Overlap ──────────────────────────────────────────────────────────────────

def overlap(urls_a, urls_b, depth: int = DEPTH):
    """Shared URLs between two ranked lists, cut at `depth`.

    The ratio divides by the shorter list (capped at depth), so a SERP that
    only returned 8 organic results isn't penalised for the missing two.
    Returns (shared_count, ratio, shared_urls)."""
    a = [normalize_url(u) for u in urls_a[:depth]]
    b = [normalize_url(u) for u in urls_b[:depth]]
    base = min(len(a), len(b), depth)
    if base == 0:
        return 0, 0.0, []
    shared = [u for u in a if u in set(b)]
    return len(shared), round(len(shared) / base, 3), shared


def verdict(ratio: float, single: float = SINGLE_INTENT, contested: float = CONTESTED) -> str:
    if ratio >= single:
        return "Single intent"
    if ratio >= contested:
        return "Contested"
    return "Distinct"


def final_risk(serp_risk, llm_risk, emb_risk):
    """Precedence: live SERP, then LLM, then embeddings.
    Returns (risk, decided_by)."""
    for risk, source in ((serp_risk, "SERP"), (llm_risk, "LLM"), (emb_risk, "Embeddings")):
        if risk and str(risk) not in ("", "nan", "None", "Unverified"):
            return str(risk), source
    return "", "None"


# ── Cache ────────────────────────────────────────────────────────────────────

class SerpCache:
    def __init__(self, folder=".serp_cache"):
        self.dir = Path(folder)
        self.dir.mkdir(exist_ok=True)

    def _path(self, *key):
        h = hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()
        return self.dir / f"{h}.json"

    def get(self, *key):
        p = self._path(*key)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def put(self, value, *key):
        self._path(*key).write_text(json.dumps(value), encoding="utf-8")


# ── Providers ────────────────────────────────────────────────────────────────

class ProviderError(RuntimeError):
    pass


def _post_with_retry(client, url, retries=4, **kw):
    for attempt in range(retries):
        try:
            r = client.post(url, **kw)
        except httpx.TransportError as e:
            if attempt == retries - 1:
                raise ProviderError(f"network error: {e}") from e
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries - 1:
                raise ProviderError(f"HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(2 ** attempt * 2)
            continue
        if r.status_code >= 400:
            raise ProviderError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise ProviderError("retries exhausted")


class PrismCrawl:
    """POST https://api.prismcrawl.com/v1/google/search, header x-api-key.
    Organic results live in data.content.results[] with type == "organic"."""

    name = "prismcrawl"
    endpoint = "https://api.prismcrawl.com/v1/google/search"
    cost_per_1k = 0.15  # USD at volume, failed requests free; check your plan

    def __init__(self):
        key = os.environ.get("PRISMCRAWL_API_KEY")
        if not key:
            raise ProviderError("PRISMCRAWL_API_KEY is not set.")
        base = os.environ.get("PRISMCRAWL_BASE_URL")
        if base:
            self.endpoint = base.rstrip("/") + "/v1/google/search"
        self.client = httpx.Client(timeout=60, headers={"x-api-key": key})

    def organic_urls(self, query, gl, hl, device):
        body = {"query": query, "gl": gl, "hl": hl, "device": device, "zero_trace": True}
        data = _post_with_retry(self.client, self.endpoint, json=body)
        if data.get("success") is False:
            raise ProviderError(f"PrismCrawl error: {str(data)[:300]}")
        results = ((data.get("data") or {}).get("content") or {}).get("results") or []
        organic = [r for r in results if r.get("type") == "organic" and r.get("url")]
        organic.sort(key=lambda r: r.get("rank") or 999)
        return [r["url"] for r in organic[:DEPTH]]


class DataForSEO:
    """Live Advanced endpoint. Basic auth. Organic items in
    tasks[0].result[0].items[] with type == "organic"."""

    name = "dataforseo"
    endpoint = "https://api.dataforseo.com/v3/serp/google/organic/live/advanced"
    cost_per_1k = 2.0  # live mode; Standard queue is cheaper but async

    # gl -> DataForSEO location_code for the common markets
    LOCATIONS = {"us": 2840, "uk": 2826, "gb": 2826, "ca": 2124, "au": 2036,
                 "de": 2276, "fr": 2250, "es": 2724, "it": 2380, "nl": 2528}

    def __init__(self):
        login = os.environ.get("DATAFORSEO_LOGIN")
        pwd = os.environ.get("DATAFORSEO_PASSWORD")
        if not login or not pwd:
            raise ProviderError("DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD are not set.")
        self.client = httpx.Client(timeout=90, auth=(login, pwd))

    def organic_urls(self, query, gl, hl, device):
        loc = self.LOCATIONS.get(gl.lower())
        if not loc:
            raise ProviderError(f"No DataForSEO location_code mapped for gl={gl!r}.")
        body = [{"keyword": query, "location_code": loc, "language_code": hl.split("-")[0],
                 "device": device, "depth": DEPTH}]
        data = _post_with_retry(self.client, self.endpoint, json=body)
        try:
            task = data["tasks"][0]
            if task.get("status_code") != 20000:
                raise ProviderError(f"DataForSEO: {task.get('status_message')}")
            items = (task.get("result") or [{}])[0].get("items") or []
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"Unexpected DataForSEO response: {str(data)[:300]}") from e
        organic = [i for i in items if i.get("type") == "organic" and i.get("url")]
        organic.sort(key=lambda i: i.get("rank_group") or 999)
        return [i["url"] for i in organic[:DEPTH]]


PROVIDERS = {"prismcrawl": PrismCrawl, "dataforseo": DataForSEO}


class SerpClient:
    """Provider plus cache. `fetch` returns the top organic URLs, or None
    when the provider failed (the pair then falls back to the LLM verdict)."""

    def __init__(self, provider="prismcrawl", gl="us", hl="en", device="desktop",
                 cache_dir=".serp_cache"):
        self.provider = PROVIDERS[provider]()
        self.gl, self.hl, self.device = gl, hl, device
        self.cache = SerpCache(cache_dir)
        self.calls = 0
        self.cache_hits = 0
        self.errors = []

    def fetch(self, query):
        key = (self.provider.name, query.lower().strip(), self.gl, self.hl, self.device)
        hit = self.cache.get(*key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        try:
            urls = self.provider.organic_urls(query, self.gl, self.hl, self.device)
        except ProviderError as e:
            self.errors.append((query, str(e)))
            return None
        self.calls += 1
        self.cache.put(urls, *key)
        return urls
