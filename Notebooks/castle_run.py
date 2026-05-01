# ── cell 1 ─────────────────────────────────────────────
print("Libraries ready")

# ── cell 2 ─────────────────────────────────────────────
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # faiss + torch OpenMP conflict on macOS

import os

BASE             = r"/Users/bitbase/workspace/github.com/rameezshafat/mos_assignment2"
OUT2             = os.path.join(BASE, "MOS_Output 2")
OUT3             = os.path.join(BASE, "MOS_Output 3")
OUT3I            = os.path.join(BASE, "MOS_Output 3", "MOS_Output")

META_FILE        = os.path.join(OUT3I, "metadata.json")
CLIP_META_FILE   = os.path.join(OUT2,  "clip_metadata.json")
BM25_FILE        = os.path.join(OUT2,  "bm25_index.pkl")
TRANS_META_FILE  = os.path.join(OUT3I, "transcript_meta.json")
FRAME_FAISS_FILE = os.path.join(OUT3,  "frame_faiss.index")
CLIP_FAISS_FILE  = os.path.join(OUT3,  "clip_faiss.index")

RESULTS_DIR = os.path.join(BASE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

for name, path in {
    "metadata.json":        META_FILE,
    "clip_metadata.json":   CLIP_META_FILE,
    "bm25_index.pkl":       BM25_FILE,
    "transcript_meta.json": TRANS_META_FILE,
    "frame_faiss.index":    FRAME_FAISS_FILE,
    "clip_faiss.index":     CLIP_FAISS_FILE,
}.items():
    ok = os.path.exists(path)
    print(f"  {'OK  ' if ok else 'MISS'} {name}")

print(f"\nResults -> {RESULTS_DIR}")

# ── cell 3 ─────────────────────────────────────────────
import json, pickle, faiss, re as _re
from datetime import datetime as _dt, timedelta as _td

with open(META_FILE) as f:
    metadata = json.load(f)
with open(CLIP_META_FILE) as f:
    clip_metadata = json.load(f)
with open(BM25_FILE, "rb") as f:
    bm25 = pickle.load(f)
with open(TRANS_META_FILE) as f:
    trans_meta = json.load(f)

frame_index = faiss.read_index(FRAME_FAISS_FILE)
clip_index  = faiss.read_index(CLIP_FAISS_FILE)

print(f"Frame metadata   : {len(metadata):,}")
print(f"Clip metadata    : {len(clip_metadata):,}")
print(f"Transcript chunks: {len(trans_meta):,}")
print(f"Frame FAISS      : {frame_index.ntotal:,} vectors")
print(f"Clip  FAISS      : {clip_index.ntotal:,} vectors")

# YouTube base-URL lookup built from frame metadata (no CSV needed)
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

# Enrich transcript entries: parse source_file path -> stream/day/wall-clock times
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

print("All indexes loaded.")

# ── cell 4 ─────────────────────────────────────────────
import clip as clip_lib, torch

device = "cpu"   # force CPU — MPS hangs on torch.jit.load for JIT CLIP models
model, preprocess = clip_lib.load("ViT-B/32", device=device)
model.eval()
print(f"CLIP ready on {device}")

# ── cell 5 ─────────────────────────────────────────────
import numpy as np, re
from collections import defaultdict

STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","for","of","and","or",
    "but","i","we","you","he","she","they","was","are","be","been",
    "have","has","had","do","did","so","if","as","by","with","this",
    "that","from","up","um","uh","yeah","okay","ok","like","just","know"
}

def tokenise(text):
    tks = re.findall(r"[a-z]+", text.lower())
    return [t for t in tks if t not in STOPWORDS and len(t) > 1]

def _secs(t):
    h, m, s = map(int, t.split(":"))
    return h*3600 + m*60 + s

def visual_search(query, top_k=10, use_clips=False):
    templates = [f"A video frame showing {query}",
                 f"A photo of {query}",
                 f"A close up of {query}"]
    with torch.no_grad():
        vecs = model.encode_text(clip_lib.tokenize(templates).to(device))
        vecs = vecs / vecs.norm(dim=-1, keepdim=True)
        tvec = vecs.mean(0, keepdim=True)
        tvec = (tvec / tvec.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    idx  = clip_index   if use_clips else frame_index
    meta = clip_metadata if use_clips else metadata
    scores, ids = idx.search(tvec, top_k)
    return [{"rank": r+1, **meta[i], "score": float(scores[0][r])}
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
    vh = visual_search(query, top_k=50, use_clips=True)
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

print("Search functions ready.")

# ── cell 6 ─────────────────────────────────────────────
QUERIES = [
    {"id":  1, "raw": "Find instances of somebody using a portable electric kitchen gadget",
     "clip": "a person using a portable electric kitchen gadget like a handheld blender or mixer",
     "bm25": "portable electric kitchen gadget blender mixer whisk"},
    {"id":  2, "raw": "Find instances of somebody operating the coffee machine",
     "clip": "a person operating an espresso coffee machine",
     "bm25": "coffee machine espresso cappuccino brewing"},
    {"id":  3, "raw": "Find instances of somebody unwrapping a sweet snack and eating it",
     "clip": "a person unwrapping a chocolate bar or candy wrapper and eating it",
     "bm25": "unwrapping chocolate candy sweet snack eating wrapper"},
    {"id":  4, "raw": "Find instances of somebody complimenting the food",
     "clip": "two people at a table smiling and enjoying a meal",
     "bm25": "delicious tastes amazing wonderful compliment food great"},
    {"id":  5, "raw": "Find instances of people singing",
     "clip": "a person singing with mouth open karaoke style",
     "bm25": "singing song lyrics karaoke voice"},
    {"id":  6, "raw": "Find the small yellow octopus toy",
     "clip": "a small bright yellow plush octopus toy with tentacles",
     "bm25": "yellow octopus toy plush"},
    {"id":  7, "raw": "Find the squirrel christmas tree ornament",
     "clip": "a squirrel shaped christmas tree ornament decoration",
     "bm25": "squirrel christmas tree ornament decoration"},
    {"id":  8, "raw": "Find the bird-shaped cookie cutter",
     "clip": "a metal bird shaped cookie cutter on a kitchen counter",
     "bm25": "bird cookie cutter baking"},
    {"id":  9, "raw": "Find the ace of spades",
     "clip": "the ace of spades playing card with a large black spade symbol",
     "bm25": "ace spades playing card"},
    {"id": 10, "raw": "Find a partially eaten apple",
     "clip": "a half eaten apple with a bite taken out showing white flesh",
     "bm25": "apple eaten bitten half"},
]
print(f"{len(QUERIES)} queries loaded.")

# ── cell 7 ─────────────────────────────────────────────
import csv, time

def save_tsv(results, qid, model):
    path = os.path.join(RESULTS_DIR, f"{qid}_{model}.tsv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rank", "stream", "day", "frame_id", "start_time", "end_time", "score", "youtube"])
        for r in results:
            w.writerow([r["rank"], r.get("stream",""), r.get("day",""),
                        r.get("frame_id",""), r.get("start_time",""),
                        r.get("end_time",""), f"{r.get('score',0):.4f}",
                        r.get("youtube","") or ""])
    return path

APPROACHES = [
    ("clip",   lambda q: visual_search(q["clip"], top_k=10, use_clips=True)),
    ("bm25",   lambda q: text_search(q["bm25"],   top_k=10)),
    ("hybrid", lambda q: hybrid_search(q["clip"],  top_k=10)),
]

for q in QUERIES:
    for name, fn in APPROACHES:
        out = os.path.join(RESULTS_DIR, f"{q['id']}_{name}.tsv")
        if os.path.exists(out) and os.path.getsize(out) > 100:
            print(f"  skip  Q{q['id']:02d} [{name}]")
            continue
        t0  = time.time()
        res = fn(q)
        save_tsv(res, q["id"], name)
        top = res[0]["score"] if res else 0
        print(f"  done  Q{q['id']:02d} [{name:6s}]  {len(res)} results  top={top:.3f}  ({time.time()-t0:.1f}s)")

print("\nAll queries complete.")

# ── cell 8 ─────────────────────────────────────────────
def load_tsv(qid, model):
    path = os.path.join(RESULTS_DIR, f"{qid}_{model}.tsv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))

for q in QUERIES:
    print("=" * 70)
    print(f"Q{q['id']}: {q['raw']}")
    for name in ["clip", "bm25", "hybrid"]:
        rows = load_tsv(q["id"], name)
        print(f"  [{name.upper()}]")
        for r in rows[:3]:
            print(f"    {r['rank']}. {r['stream']:10s} {r['start_time']}-{r['end_time']}  score={r['score']}")
    print()
