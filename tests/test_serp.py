import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import serp
from cannibalize import choose_query, consensus_topics


def test_normalize_strips_noise():
    assert serp.normalize_url("https://www.Example.com/a/b/?utm_source=x&id=2#top") == "example.com/a/b?id=2"
    assert serp.normalize_url("http://example.com") == "example.com/"
    assert serp.normalize_url("example.com/x/") == "example.com/x"


def test_overlap_counts_normalized_matches():
    a = ["https://www.a.com/1", "https://b.com/2/", "https://c.com/3"]
    b = ["http://a.com/1?gclid=9", "https://b.com/2", "https://z.com/9"]
    shared, ratio, urls = serp.overlap(a, b)
    assert shared == 2
    assert ratio == round(2 / 3, 3)


def test_overlap_empty_serp_is_zero():
    assert serp.overlap([], ["https://a.com"]) == (0, 0.0, [])


def test_verdict_thresholds():
    assert serp.verdict(0.7) == "Single intent"
    assert serp.verdict(0.69) == "Contested"
    assert serp.verdict(0.4) == "Contested"
    assert serp.verdict(0.39) == "Distinct"


def test_final_risk_precedence():
    assert serp.final_risk("Low", "High", "High") == ("Low", "SERP")
    assert serp.final_risk("", "Medium", "High") == ("Medium", "LLM")
    assert serp.final_risk("", "Unverified", "High") == ("High", "Embeddings")


def test_query_prefers_gsc_then_topic():
    gsc = {"site.com/p": "real query"}
    assert choose_query("https://www.site.com/p/", "llm topic", "Title", gsc) == ("real query", "GSC")
    assert choose_query("https://site.com/q", "llm topic", "Title", gsc) == ("llm topic", "LLM topic")
    assert choose_query("https://site.com/q", "", "", {}) == ("q", "Slug")


def test_consensus_topic_is_most_frequent_per_url():
    pairs = pd.DataFrame({
        "URL A": ["u1", "u1", "u1"], "URL B": ["u2", "u3", "u4"],
        "Topic A": ["pva adhesive", "PVA adhesive", "everbuild pva product"],
        "Topic B": ["x", "y", "z"],
    })
    t = consensus_topics(pairs, ["URL A", "URL B"], ["Topic A", "Topic B"])
    assert t["u1"] == "pva adhesive"


def test_cache_roundtrip(tmp_path):
    c = serp.SerpCache(tmp_path / "c")
    assert c.get("p", "q") is None
    c.put(["https://a.com"], "p", "q")
    assert c.get("p", "q") == ["https://a.com"]
