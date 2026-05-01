"""
Interactive query CLI for the CASTLE 2024 multimodal retrieval system.

Usage:
    python interactive.py

Loads all indexes once at startup, then accepts queries until the user types 'quit'.
"""

import os, sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

BASE             = os.path.dirname(os.path.abspath(__file__))
OUT2             = os.path.join(BASE, "MOS_Output 2")
OUT3             = os.path.join(BASE, "MOS_Output 3")
OUT3I            = os.path.join(BASE, "MOS_Output 3", "MOS_Output")

META_FILE        = os.path.join(OUT3I, "metadata.json")
CLIP_META_FILE   = os.path.join(OUT2,  "clip_metadata.json")
BM25_FILE        = os.path.join(OUT2,  "bm25_index.pkl")
TRANS_META_FILE  = os.path.join(OUT3I, "transcript_meta.json")
FRAME_FAISS_FILE = os.path.join(OUT3,  "frame_faiss.index")
CLIP_FAISS_FILE  = os.path.join(OUT3,  "clip_faiss.index")

# ── Load indexes ──────────────────────────────────────────────────────────────
print("Loading indexes...", flush=True)
import json, pickle, faiss, re as _re
from datetime import datetime as _dt, timedelta as _td

with open(META_FILE)       as f: metadata      = json.load(f)
with open(CLIP_META_FILE)  as f: clip_metadata = json.load(f)
with open(BM25_FILE, "rb") as f: bm25          = pickle.load(f)
with open(TRANS_META_FILE) as f: trans_meta    = json.load(f)

frame_index = faiss.read_index(FRAME_FAISS_FILE)
clip_index  = faiss.read_index(CLIP_FAISS_FILE)

# YouTube URL helper
_yt_base = {}
for _m in metadata:
    _yt = _m.get("youtube") or ""
    if _yt and "?" in _yt:
        _key = (_m["stream"], _m["day"], int(_m["start_time"].split(":")[0]))
        _yt_base.setdefault(_key, _yt.split("?")[0])

def _yt_link(stream, day, t):
    try:
        h, mn, s = map(int, t.split(":"))
        b = _yt_base.get((stream, day, h))
        return f"{b}?t={mn*60+s}s" if b else None
    except Exception:
        return None

# Enrich transcript entries
for e in trans_meta:
    src = (e.get("source_file") or "").replace("\\", "/")
    sm  = _re.search(r"/transcripts/([^/]+)/", src, _re.IGNORECASE)
    dm  = _re.search(r"day(\d+)",              src, _re.IGNORECASE)
    hm  = _re.search(r"/(\d{2})\.json",        src)
    e["stream"]     = sm.group(1).lower() if sm else "unknown"
    e["day"]        = int(dm.group(1))    if dm else 1
    hour            = int(hm.group(1))    if hm else 8
    ss = float(e.get("start") or 0)
    es = float(e.get("end")   or ss + 5)
    base = _dt(2024, 1, 1, hour, 0, 0)
    e["start_time"] = (base + _td(seconds=ss)).strftime("%H:%M:%S")
    e["end_time"]   = (base + _td(seconds=es)).strftime("%H:%M:%S")
    e["youtube"]    = _yt_link(e["stream"], e["day"], e["start_time"])

# ── CLIP model ────────────────────────────────────────────────────────────────
print("Loading CLIP ViT-B/32 (CPU)...", flush=True)
import clip as clip_lib, torch, numpy as np
from collections import defaultdict

device = "cpu"
model, preprocess = clip_lib.load("ViT-B/32", device=device)
model.eval()
print("Ready.\n", flush=True)

# ── Search functions ──────────────────────────────────────────────────────────
STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","for","of","and","or",
    "but","i","we","you","he","she","they","was","are","be","been",
    "have","has","had","do","did","so","if","as","by","with","this",
    "that","from","up","um","uh","yeah","okay","ok","like","just","know"
}

def tokenise(text):
    tks = _re.findall(r"[a-z]+", text.lower())
    return [t for t in tks if t not in STOPWORDS and len(t) > 1]

def _secs(t):
    h, m, s = map(int, t.split(":"))
    return h*3600 + m*60 + s

def visual_search(query, top_k=10):
    templates = [f"A video frame showing {query}",
                 f"A photo of {query}",
                 f"A close up of {query}"]
    with torch.no_grad():
        vecs = model.encode_text(clip_lib.tokenize(templates).to(device))
        vecs = vecs / vecs.norm(dim=-1, keepdim=True)
        tvec = vecs.mean(0, keepdim=True)
        tvec = (tvec / tvec.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    scores, ids = clip_index.search(tvec, top_k)
    return [{"rank": r+1, **clip_metadata[i], "score": float(scores[0][r])}
            for r, i in enumerate(ids[0]) if i >= 0]

def text_search(query, top_k=10):
    toks = tokenise(query)
    if not toks:
        return []
    sc  = bm25.get_scores(toks)
    top = np.argsort(sc)[::-1][:top_k]
    return [{"rank": r+1, **trans_meta[i], "score": float(sc[i])}
            for r, i in enumerate(top) if sc[i] > 0]

def _norm(arr):
    a = np.array(arr, dtype=np.float32)
    lo, hi = a.min(), a.max()
    return np.zeros_like(a) if hi - lo < 1e-9 else (a - lo) / (hi - lo)

def hybrid_search(query, top_k=10, vw=0.7, bw=0.3, boost=0.2, window=30):
    vh = visual_search(query, top_k=50)
    th = text_search(query,   top_k=50)
    vn, tn = _norm([h["score"] for h in vh]), _norm([h["score"] for h in th])
    fused = {}
    for h, s in zip(vh, vn):
        k = (h["stream"], h["day"], h["start_time"])
        fused[k] = {**h, "score": vw*float(s), "_src": {"clip"}}
    for h, s in zip(th, tn):
        k = (h["stream"], h["day"], h["start_time"])
        if k in fused:
            fused[k]["score"] += bw*float(s); fused[k]["_src"].add("bm25")
        else:
            fused[k] = {**h, "score": bw*float(s), "_src": {"bm25"}}
    by_stream = defaultdict(list)
    for item in fused.values():
        by_stream[(item["stream"], item["day"])].append(item)
    for items in by_stream.values():
        ci = [i for i in items if "clip" in i["_src"]]
        bi = [i for i in items if "bm25" in i["_src"]]
        for c in ci:
            if any(abs(_secs(b["start_time"]) - _secs(c["start_time"])) <= window for b in bi):
                c["score"] += boost
    ranked = sorted(fused.values(), key=lambda x: -x["score"])[:top_k]
    for r, item in enumerate(ranked, 1):
        item["rank"] = r; item.pop("_src", None)
    return ranked

# ── Display helper ─────────────────────────────────────────────────────────────
def show(results):
    if not results:
        print("  (no results)")
        return
    for r in results:
        yt = r.get("youtube") or ""
        snippet = r.get("text", "")[:80].replace("\n", " ")
        print(f"  {r['rank']:2d}. [{r.get('stream','?'):10s} d{r.get('day','?')} "
              f"{r.get('start_time','?')}-{r.get('end_time','?')}]  "
              f"score={r['score']:.4f}")
        if snippet:
            print(f"      \"{snippet}\"")
        if yt:
            print(f"      {yt}")

# ── Interactive loop ──────────────────────────────────────────────────────────
MODES = {"1": "clip", "2": "bm25", "3": "hybrid",
         "clip": "clip", "bm25": "bm25", "hybrid": "hybrid"}

print("=" * 60)
print("CASTLE 2024 Interactive Retrieval")
print("=" * 60)
print("Modes:  1=CLIP visual   2=BM25 text   3=Hybrid (default)")
print("Type 'quit' to exit.\n")

while True:
    try:
        raw = input("Query> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break

    if not raw:
        continue
    if raw.lower() in ("quit", "exit", "q"):
        break

    # Optional mode prefix: e.g. "clip: coffee machine"
    mode = "hybrid"
    if ":" in raw:
        prefix, _, rest = raw.partition(":")
        if prefix.strip().lower() in MODES:
            mode = MODES[prefix.strip().lower()]
            raw = rest.strip()

    # Also accept leading number: "2 coffee machine"
    parts = raw.split(None, 1)
    if parts[0] in MODES:
        mode = MODES[parts[0]]
        raw = parts[1] if len(parts) > 1 else ""

    if not raw:
        print("  (empty query)")
        continue

    import time
    t0 = time.time()
    if mode == "clip":
        results = visual_search(raw)
    elif mode == "bm25":
        results = text_search(raw)
    else:
        results = hybrid_search(raw)

    elapsed = time.time() - t0
    print(f"\n[{mode.upper()}] Top {len(results)} results for: \"{raw}\"  ({elapsed*1000:.0f} ms)\n")
    show(results)
    print()
