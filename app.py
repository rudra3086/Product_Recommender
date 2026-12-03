import pickle
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from rapidfuzz import fuzz, process

st.set_page_config(
    page_title="Office Products Recommender",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

import inspect
# works on both older and newer Streamlit versions
STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}

RRF_K = 60      # Reciprocal Rank Fusion constant used in the project
POOL = 20       # items taken from each ranked list before fusion

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; }
.stApp {
    background:
        radial-gradient(circle at top left, rgba(37,99,235,0.08), transparent 30%),
        radial-gradient(circle at top right, rgba(20,184,166,0.08), transparent 24%),
        linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
    color: #0f172a;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1240px; }

/* sidebar */
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid rgba(15,23,42,0.08); }
section[data-testid="stSidebar"] h3 { font-size: 0.8rem; letter-spacing: .08em; text-transform: uppercase; color: #64748b; margin-top: .4rem; }

/* hero */
.hero { padding: 1.6rem 1.8rem 1.3rem; border-radius: 26px; border: 1px solid rgba(15,23,42,0.08);
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%); box-shadow: 0 18px 50px rgba(15,23,42,0.07); margin-bottom: 1.1rem; }
.eyebrow { display:inline-block; padding:.3rem .7rem; border-radius:999px; background:#e0e7ff; color:#3730a3;
           font-size:.72rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
.hero h1 { margin:.7rem 0 .4rem; font-size: clamp(1.9rem, 3vw, 2.9rem); line-height:1.05; font-weight:800; color:#0f172a; }
.hero p { margin:0; color:#475569; line-height:1.65; max-width:780px; }
.stat-row { display:flex; flex-wrap:wrap; gap:.7rem; margin-top:1.1rem; }
.stat { background:#fff; border:1px solid rgba(15,23,42,0.08); border-radius:16px; padding:.6rem 1rem; min-width:130px; }
.stat b { display:block; font-size:1.2rem; color:#0f172a; }
.stat span { font-size:.75rem; color:#64748b; font-weight:600; letter-spacing:.04em; text-transform:uppercase; }

.section-label { margin:.2rem 0 .6rem; font-size:.78rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:#64748b; }

/* cards */
.card, .rec, .empty { background: rgba(255,255,255,0.97); border:1px solid rgba(15,23,42,0.08);
                      box-shadow: 0 10px 26px rgba(15,23,42,0.05); }
.card { border-radius: 22px; padding: 1rem 1.1rem; }
.empty { border-radius: 18px; padding: 1rem 1.1rem; color:#475569; }
.p-img { height: 230px; border-radius: 16px; background:#f1f5f9 center/contain no-repeat; display:flex; align-items:center; justify-content:center; font-size:3rem; margin-bottom:.9rem; }
.p-title { font-size:1.08rem; font-weight:700; line-height:1.4; margin:0 0 .6rem; color:#0f172a; }
.chips { display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.5rem; }
.chip { padding:.3rem .65rem; border-radius:999px; background:#f8fafc; border:1px solid rgba(15,23,42,0.08); color:#334155; font-size:.8rem; }

.rec { display:flex; gap:.9rem; border-radius:18px; padding:.8rem .9rem; margin-bottom:.65rem; align-items:flex-start; }
.rank { flex:0 0 30px; height:30px; border-radius:50%; background:#0f172a; color:#fff; font-weight:700; font-size:.82rem; display:flex; align-items:center; justify-content:center; margin-top:.1rem; }
.thumb { flex:0 0 74px; height:74px; border-radius:12px; background:#f1f5f9 center/contain no-repeat; display:flex; align-items:center; justify-content:center; font-size:1.5rem; }
.rec-body { flex:1; min-width:0; }
.rec-body h4 { margin:0 0 .25rem; font-size:.94rem; line-height:1.4; color:#0f172a; font-weight:600; }
.meta { color:#64748b; font-size:.82rem; }
.tags { display:flex; flex-wrap:wrap; gap:.35rem; margin-top:.45rem; }
.tag { font-size:.72rem; font-weight:600; padding:.2rem .5rem; border-radius:999px; }
.tag.src { background:#e0e7ff; color:#3730a3; }
.tag.why { background:#dcfce7; color:#166534; }
.bar { height:6px; border-radius:999px; background:#e2e8f0; overflow:hidden; margin-top:.55rem; }
.fill { height:100%; background:linear-gradient(90deg,#2563eb,#14b8a6); }
.score { font-size:.74rem; font-weight:700; color:#0f766e; background:rgba(15,118,110,0.10); padding:.25rem .55rem; border-radius:999px; white-space:nowrap; }
.rec-head { display:flex; justify-content:space-between; gap:.6rem; align-items:flex-start; }
.compact .thumb { display:none; } .compact .rank { flex-basis:26px; height:26px; font-size:.75rem; }

/* inputs and tabs */
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div { background:#fff; border-radius:14px !important; border-color:rgba(15,23,42,0.12) !important; }
div[data-testid="stTextInput"] input { color:#0f172a !important; -webkit-text-fill-color:#0f172a !important; padding:.75rem .9rem; }
div[data-testid="stTextInput"] input::placeholder { color:#64748b !important; -webkit-text-fill-color:#64748b !important; opacity:1 !important; }
div[data-testid="stSelectbox"] * { color:#0f172a !important; }
button[data-baseweb="tab"] { font-weight:600; }
div[data-testid="stMetric"] { background:#fff; border:1px solid rgba(15,23,42,0.08); border-radius:16px; padding:.7rem 1rem; }

/* ---- contrast hardening: force readable colours whatever theme the viewer uses ---- */
:root { color-scheme: light; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background-color:#f8fafc; color:#0f172a; }
.stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp label, .stApp legend,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stRadio"] *, [data-testid="stCheckbox"] *, [data-testid="stSlider"] *,
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stMetric"] *, [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
button[data-baseweb="tab"], button[data-baseweb="tab"] * { color:#0f172a !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color:#475569 !important; }
button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] * { color:#1d4ed8 !important; }
/* keep coloured pieces of the custom cards as designed */
.rank { color:#ffffff !important; }
.tag.src { color:#3730a3 !important; } .tag.why { color:#166534 !important; }
.score { color:#0f766e !important; } .eyebrow { color:#3730a3 !important; }
.hero p, .meta, .stat span { color:#475569 !important; }
.hero h1, .p-title, .rec-body h4, .stat b { color:#0f172a !important; }

/* sidebar */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background:#ffffff !important; }
section[data-testid="stSidebar"] h3 { color:#64748b !important; }
section[data-testid="stSidebar"] button { background:#f1f5f9 !important; border:1px solid rgba(15,23,42,0.12) !important; }
section[data-testid="stSidebar"] button, section[data-testid="stSidebar"] button * { color:#0f172a !important; }

/* search box and select: white field, dark text, visible border */
div[data-baseweb="input"], div[data-baseweb="input"] > div, div[data-baseweb="base-input"],
div[data-baseweb="select"] > div { background-color:#ffffff !important; border:1px solid #94a3b8 !important; }
div[data-testid="stTextInput"] input, div[data-baseweb="input"] input, div[data-baseweb="base-input"] input {
    background-color:#ffffff !important; color:#0f172a !important; -webkit-text-fill-color:#0f172a !important; caret-color:#0f172a !important; }
div[data-testid="stTextInput"] input::placeholder { color:#64748b !important; -webkit-text-fill-color:#64748b !important; opacity:1 !important; }
div[data-testid="stSelectbox"] svg { fill:#475569 !important; }
div[data-testid="stDownloadButton"] button { background:#ffffff !important; border:1px solid #94a3b8 !important; }
div[data-testid="stDownloadButton"] button, div[data-testid="stDownloadButton"] button * { color:#0f172a !important; }
.notice { border-radius:14px; padding:.8rem 1rem; margin:.5rem 0; font-size:.92rem; }
.notice.info { background:#dbeafe; color:#1e3a8a !important; border:1px solid #93c5fd; }
.notice.ok { background:#dcfce7; color:#14532d !important; border:1px solid #86efac; }
</style>

"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Artifacts (local ./artifacts folder first, Hugging Face repo as fallback)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model artifacts…")
def load_artifacts():
    repo_id = "24CS075/ProductRecommender"
    local_dir = Path("artifacts")

    def resolve(filename):
        p = local_dir / filename
        return str(p) if p.exists() else hf_hub_download(repo_id=repo_id, filename=filename)

    meta = pd.read_pickle(resolve("meta_filtered.pkl"))
    emb = np.load(resolve("item_embeddings.npy"))
    idx = faiss.read_index(resolve("faiss.index"))
    with open(resolve("item2idx.pkl"), "rb") as f:
        item2idx = pickle.load(f)
    with open(resolve("idx2item.pkl"), "rb") as f:
        idx2item = pickle.load(f)
    with open(resolve("cf_top100.pkl"), "rb") as f:
        cf = pickle.load(f)
    return meta, emb, idx, item2idx, idx2item, cf


meta_filtered, item_embeddings, index, item2idx, idx2item, cf_top100 = load_artifacts()


@st.cache_resource
def prepare_search():
    titles = meta_filtered["title"].fillna("").astype(str).tolist()
    lower = [t.lower() for t in titles]
    pop = pd.to_numeric(meta_filtered["rating_number"], errors="coerce").fillna(0).to_numpy()
    return titles, lower, pd.Series(lower), pop


titles, titles_lower, titles_series, popularity = prepare_search()


# ---------------------------------------------------------------------------
# Helpers: product info
# ---------------------------------------------------------------------------
def as_list(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [str(i) for i in x]
    return []


def image_url(row):
    imgs = row.get("images") if hasattr(row, "get") else None
    try:
        if isinstance(imgs, dict):
            for key in ("large", "hi_res", "thumb"):
                for u in as_list(imgs.get(key)):
                    if u.startswith("http"):
                        return u
        elif isinstance(imgs, (list, tuple, np.ndarray)):
            for it in imgs:
                if isinstance(it, dict):
                    for key in ("large", "hi_res", "thumb"):
                        u = it.get(key)
                        if isinstance(u, str) and u.startswith("http"):
                            return u
    except Exception:
        pass
    return None


def product(idx):
    r = meta_filtered.iloc[int(idx)]
    price = pd.to_numeric(r.get("price"), errors="coerce")
    rating = pd.to_numeric(r.get("average_rating"), errors="coerce")
    nrat = pd.to_numeric(r.get("rating_number"), errors="coerce")
    store = r.get("store")
    return {
        "idx": int(idx),
        "title": str(r.get("title") or "Untitled product"),
        "store": "Unknown brand" if pd.isna(store) or not str(store).strip() else str(store),
        "price": None if pd.isna(price) else float(price),
        "rating": None if pd.isna(rating) else float(rating),
        "n_ratings": None if pd.isna(nrat) else int(nrat),
        "categories": as_list(r.get("categories")),
        "features": as_list(r.get("features")),
        "image": image_url(r),
    }


def fmt_price(p):
    return "—" if p is None else f"${p:,.2f}"


def fmt_rating(p):
    if p["rating"] is None:
        return "No rating"
    n = f" ({p['n_ratings']:,})" if p["n_ratings"] else ""
    return f"★ {p['rating']:.1f}{n}"


def img_style(url):
    return f"background-image:url('{quote(url, safe=':/?=&%._-~')}')" if url else ""


# ---------------------------------------------------------------------------
# Search: exact phrase -> all words -> fuzzy (as built in the project)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def search_products(query, topk=12):
    q = query.strip().lower()
    if not q:
        return []
    out, seen = [], set()

    def add(idxs, score, kind):
        # inside one tier, more-rated (more popular) products come first
        for i in sorted(idxs, key=lambda i: -popularity[i]):
            if i not in seen:
                seen.add(i)
                out.append({"idx": int(i), "title": titles[i], "score": score, "kind": kind})
                if len(out) >= topk:
                    return True
        return False

    if add(np.flatnonzero(titles_series.str.contains(q, regex=False).to_numpy()), 100, "Exact phrase"):
        return out
    tokens = re.findall(r"\w+", q)
    if tokens:
        mask = np.ones(len(titles_series), dtype=bool)
        for t in tokens:
            mask &= titles_series.str.contains(t, regex=False).to_numpy()
        if add(np.flatnonzero(mask), 95, "All words"):
            return out
    for _, score, i in process.extract(q, titles_lower, scorer=fuzz.token_set_ratio, score_cutoff=80, limit=topk * 2):
        if i not in seen:
            seen.add(i)
            out.append({"idx": int(i), "title": titles[i], "score": float(score), "kind": "Fuzzy"})
            if len(out) >= topk:
                break
    return out


# ---------------------------------------------------------------------------
# Recommenders
# ---------------------------------------------------------------------------
def sbert_list(idx, k=POOL):
    vec = np.ascontiguousarray(item_embeddings[idx:idx + 1], dtype=np.float32)
    D, I = index.search(vec, k + 1)
    return [(int(i), float(s)) for s, i in zip(D[0], I[0]) if i >= 0 and int(i) != idx][:k]


def cf_list(idx, k=POOL):
    out = []
    for asin, score in cf_top100.get(idx2item[idx], []):
        j = item2idx.get(asin)
        if j is not None and int(j) != idx:
            out.append((int(j), float(score)))
            if len(out) >= k:
                break
    return out


def hybrid_list(idx, k=POOL):
    s, c = sbert_list(idx, k), cf_list(idx, k)
    scores, src = {}, {}
    for name, lst in (("SBERT", s), ("CF", c)):
        for rank, (j, _) in enumerate(lst, start=1):
            scores[j] = scores.get(j, 0.0) + 1.0 / (RRF_K + rank)
            src.setdefault(j, {})[name] = rank
    fused = [(j, sc, src[j]) for j, sc in sorted(scores.items(), key=lambda x: -x[1])]
    return fused, s, c


def reasons(q, r):
    tags = []
    if q["store"] == r["store"] and q["store"] != "Unknown brand":
        tags.append("Same brand")
    if set(q["categories"]) & set(r["categories"]):
        tags.append("Same category")
    words = lambda p: {w for w in re.findall(r"\w+", " ".join(p["features"]).lower()) if len(w) > 3}
    if len(words(q) & words(r)) > 5:
        tags.append("Similar features")
    return tags


# ---------------------------------------------------------------------------
# HTML renderers
# ---------------------------------------------------------------------------
def rec_card(rank, p, score_text, frac, tags_src=(), tags_why=(), compact=False):
    tags = "".join(f"<span class='tag src'>{escape(t)}</span>" for t in tags_src) + \
           "".join(f"<span class='tag why'>✓ {escape(t)}</span>" for t in tags_why)
    thumb = f"<div class='thumb' style=\"{img_style(p['image'])}\">{'' if p['image'] else '📦'}</div>"
    html = (
        f"<div class='rec {'compact' if compact else ''}'>"
        f"<div class='rank'>{rank}</div>{thumb}"
        f"<div class='rec-body'><div class='rec-head'><h4>{escape(p['title'])}</h4>"
        f"<span class='score'>{escape(score_text)}</span></div>"
        f"<div class='meta'>{escape(p['store'])} · {escape(fmt_rating(p))} · {escape(fmt_price(p['price']))}</div>"
        f"<div class='tags'>{tags}</div>"
        f"<div class='bar'><div class='fill' style='width:{max(0, min(frac, 1)) * 100:.0f}%'></div></div>"
        f"</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def empty(msg):
    st.markdown(f"<div class='empty'>{escape(msg)}</div>", unsafe_allow_html=True)


def notice(msg, kind="info"):
    st.markdown(f"<div class='notice {kind}'>{escape(msg)}</div>", unsafe_allow_html=True)


def label(text):
    st.markdown(f"<div class='section-label'>{escape(text)}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def set_query(text):
    st.session_state["query"] = text


with st.sidebar:
    st.markdown("### Recommendation method")
    method = st.radio(
        "Method", ["Hybrid (RRF)", "Content (SBERT)", "Collaborative (CF)"],
        label_visibility="collapsed",
        help="Hybrid merges the SBERT and collaborative lists with Reciprocal Rank Fusion.",
    )
    st.markdown("### Results")
    topn = st.slider("Number of recommendations", 5, 20, 10)
    st.markdown("### Filters")
    only_brand = st.checkbox("Only the same brand")
    min_rating = st.slider("Minimum average rating", 0.0, 5.0, 0.0, 0.5)
    st.markdown("### Try an example")
    for ex in ["OCR pen", "Samsung toner", "sticky notes", "desk organizer"]:
        st.button(ex, on_click=set_query, args=(ex,), **STRETCH)
    st.markdown("---")
    st.caption("SBERT all-MiniLM-L6-v2 · FAISS · item-based collaborative filtering · Reciprocal Rank Fusion (k = 60)")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""<div class='hero'>
    <span class='eyebrow'>Hybrid recommender · Amazon Office Products</span>
    <h1>Find the right product, and see why it was recommended</h1>
    <p>Search a product, then compare recommendations from product text (SBERT), customer buying behaviour
    (collaborative filtering) and their combination (Reciprocal Rank Fusion).</p>
    <div class='stat-row'>
      <div class='stat'><b>{len(meta_filtered):,}</b><span>Products</span></div>
      <div class='stat'><b>223,308</b><span>Users</span></div>
      <div class='stat'><b>1.35M</b><span>Training interactions</span></div>
      <div class='stat'><b>3.4%</b><span>Hybrid Recall@10</span></div>
    </div></div>""",
    unsafe_allow_html=True,
)

label("Search")
query = st.text_input("Product search", key="query",
                      placeholder="Search for items like OCR pen, Samsung toner, sticky notes",
                      label_visibility="collapsed")

selected_idx, results = None, []
if query.strip():
    results = search_products(query)
    if results:
        by_idx = {r["idx"]: r for r in results}
        selected_idx = st.selectbox(
            f"{len(results)} matching products. Pick one:",
            [r["idx"] for r in results],
            format_func=lambda i: f"{by_idx[i]['title'][:110]}   ·   {by_idx[i]['kind']}",
        )
    else:
        empty("No products matched your search. Try a shorter or broader query.")

tab_rec, tab_cmp, tab_data, tab_eval, tab_how = st.tabs(
    ["🔎 Recommendations", "⚖️ Compare methods", "📊 Dataset insights", "🧪 Evaluation", "ℹ️ How it works"]
)

# ---------------------------------------------------------------------------
# Tab 1: recommendations
# ---------------------------------------------------------------------------
if selected_idx is not None:
    q = product(selected_idx)
    fused, s_list, c_list = hybrid_list(selected_idx)

    if method.startswith("Hybrid"):
        cand = [(j, sc, [f"{n} #{r}" for n, r in src.items()]) for j, sc, src in fused]
        top = cand[0][1] if cand else 1
        norm = lambda sc: sc / top
        fmt = lambda sc: f"RRF {sc:.4f}"
    elif method.startswith("Content"):
        cand = [(j, sc, ["SBERT"]) for j, sc in s_list]
        norm = lambda sc: sc
        fmt = lambda sc: f"cos {sc:.3f}"
    else:
        cand = [(j, sc, ["CF"]) for j, sc in c_list]
        mx = max((sc for _, sc, _ in cand), default=1) or 1
        norm = lambda sc: sc / mx
        fmt = lambda sc: f"sim {sc:.3f}"

    rows = []
    for j, sc, srcs in cand:
        p = product(j)
        if only_brand and p["store"] != q["store"]:
            continue
        if min_rating and (p["rating"] is None or p["rating"] < min_rating):
            continue
        rows.append((p, sc, srcs, reasons(q, p)))
    rows = rows[:topn]

    with tab_rec:
        left, right = st.columns([1, 1.7], gap="large")
        with left:
            label("Selected product")
            chips = "".join(f"<span class='chip'>{escape(c)}</span>" for c in q["categories"][:4])
            st.markdown(
                f"<div class='card'><div class='p-img' style=\"{img_style(q['image'])}\">{'' if q['image'] else '📦'}</div>"
                f"<div class='p-title'>{escape(q['title'])}</div>"
                f"<div class='chips'><span class='chip'>Brand: {escape(q['store'])}</span>"
                f"<span class='chip'>{escape(fmt_rating(q))}</span>"
                f"<span class='chip'>Price: {escape(fmt_price(q['price']))}</span></div>"
                f"<div class='chips'>{chips}</div></div>",
                unsafe_allow_html=True,
            )
            if q["features"]:
                with st.expander("Product features"):
                    for f in q["features"][:8]:
                        st.markdown(f"- {f}")
            if not c_list:
                notice("This product has no collaborative neighbours (rarely bought). "
                       "Hybrid results fall back to content similarity only.", "info")
        with right:
            label(f"Top {len(rows)} · {method}")
            if rows:
                for rank, (p, sc, srcs, why) in enumerate(rows, start=1):
                    rec_card(rank, p, fmt(sc), norm(sc), srcs, why)
                df = pd.DataFrame([{
                    "rank": i, "title": p["title"], "brand": p["store"], "price": p["price"],
                    "average_rating": p["rating"], "score": round(sc, 4), "method": method,
                    "reasons": "; ".join(why),
                } for i, (p, sc, _, why) in enumerate(rows, start=1)])
                st.download_button("⬇️ Download recommendations (CSV)", df.to_csv(index=False).encode("utf-8"),
                                   file_name="recommendations.csv", mime="text/csv")
            else:
                empty("No recommendations match the current filters. Relax the brand or rating filter in the sidebar.")

    # -----------------------------------------------------------------------
    # Tab 2: compare methods
    # -----------------------------------------------------------------------
    with tab_cmp:
        both = {j for j, _ in s_list} & {j for j, _ in c_list}
        m1, m2, m3 = st.columns(3)
        m1.metric("SBERT list", len(s_list))
        m2.metric("Collaborative list", len(c_list))
        m3.metric("Items in both lists", len(both))
        st.caption("A small overlap means the two models carry different information, which is why fusing them helps.")
        cols = st.columns(3, gap="medium")
        n = 6
        with cols[0]:
            label("Similar by meaning (SBERT)")
            for r, (j, sc) in enumerate(s_list[:n], 1):
                rec_card(r, product(j), f"cos {sc:.3f}", sc, compact=True)
        with cols[1]:
            label("Customers also bought (CF)")
            if c_list:
                mx = c_list[0][1] or 1
                for r, (j, sc) in enumerate(c_list[:n], 1):
                    rec_card(r, product(j), f"sim {sc:.3f}", sc / mx, compact=True)
            else:
                empty("No collaborative neighbours for this product.")
        with cols[2]:
            label("Hybrid (RRF)")
            top = fused[0][1] if fused else 1
            for r, (j, sc, src) in enumerate(fused[:n], 1):
                rec_card(r, product(j), f"RRF {sc:.4f}", sc / top, [f"{a} #{b}" for a, b in src.items()], compact=True)
else:
    with tab_rec:
        empty("Start with a search above, or click an example in the sidebar, to see recommendations.")
    with tab_cmp:
        empty("Select a product first to compare SBERT, collaborative and hybrid recommendations side by side.")

# ---------------------------------------------------------------------------
# Tab 3: dataset insights (values from the project notebooks)
# ---------------------------------------------------------------------------
with tab_data:
    st.caption("Figures come from the exploratory analysis of the training data in the project notebooks.")
    a, b, c, d = st.columns(4)
    a.metric("Training interactions", "1,354,262")
    b.metric("Users", "223,308")
    c.metric("Items", "77,225")
    d.metric("Five-star ratings", "73.5%")
    left, right = st.columns(2, gap="large")
    with left:
        label("Rating distribution")
        st.bar_chart(pd.DataFrame({"Interactions": [55159, 39851, 80494, 183419, 995339]},
                                  index=["1★", "2★", "3★", "4★", "5★"]))
        st.caption("Ratings are heavily skewed to 5 stars, so the purchase event itself is the signal.")
    with right:
        label("Long tail of item popularity")
        st.bar_chart(pd.DataFrame({"Items": [24819, 47522, 63841, 72778, 77225]},
                                  index=["≤ 5", "≤ 10", "≤ 20", "≤ 50", "All"]))
        st.caption("32.1% of items have 5 or fewer interactions, which is hard for collaborative filtering.")
    label("Summary statistics")
    st.dataframe(pd.DataFrame({
        "Measure": ["Interactions per user", "Interactions per item"],
        "Min": [3, 1], "Median": [4, 8], "Mean": [6.06, 17.54], "Max": [716, 2790],
    }), hide_index=True, **STRETCH)
    label("Live catalogue facts (from the loaded metadata)")
    k1, k2, k3 = st.columns(3)
    k1.metric("Products loaded", f"{len(meta_filtered):,}")
    k2.metric("Distinct brands", f"{meta_filtered['store'].nunique():,}")
    k3.metric("Products with a price", f"{pd.to_numeric(meta_filtered['price'], errors='coerce').notna().sum():,}")

# ---------------------------------------------------------------------------
# Tab 4: evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    st.markdown("**Protocol.** 1,000 random validation interactions (seed 42). The last item of the user's history is the query; "
                "the item bought next is the target. A hit means the target is in the top 10.")
    ev = pd.DataFrame({
        "Method": ["SBERT (top 10)", "Collaborative (top 10)", "Concatenation (top 10)", "RRF hybrid (top 10)", "Union (up to 20 items)"],
        "Hits of 1,000": [25, 26, 25, 34, 41],
        "Recall@10 (%)": [2.5, 2.6, 2.5, 3.4, 4.1],
    })
    l, r = st.columns([1, 1.2], gap="large")
    with l:
        st.dataframe(ev, hide_index=True, **STRETCH)
        notice("RRF is the best method that returns ten items: 3.4% versus 2.6% for the best single model.", "ok")
        st.caption("The union returns up to 20 items, so it is not comparable with the top-10 methods. "
                   "A random guess among 77,225 products would score about 0.013%.")
    with r:
        st.bar_chart(ev.set_index("Method")[["Recall@10 (%)"]])

# ---------------------------------------------------------------------------
# Tab 5: how it works
# ---------------------------------------------------------------------------
with tab_how:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Pipeline")
        st.markdown(
            "1. **Search** finds the product: exact phrase, then all words, then fuzzy match.\n"
            "2. **Content model:** title, store, categories and features (first 1,200 characters) are encoded by "
            "all-MiniLM-L6-v2 into 384-dimensional vectors and searched with FAISS (cosine similarity).\n"
            "3. **Collaborative model:** items bought by the same users are linked; the 100 most similar items are stored per item.\n"
            "4. **Fusion:** the two top-20 lists are merged with Reciprocal Rank Fusion.\n"
            "5. **Explanation:** tags show shared brand, shared category and shared feature words."
        )
        st.markdown("#### Why Reciprocal Rank Fusion?")
        st.markdown("SBERT scores (about 0.78 to 0.85) and collaborative scores (about 0.37 to 0.41) are on different scales, "
                    "so RRF combines **ranks** instead of scores.")
    with c2:
        st.markdown("#### Formulas")
        st.latex(r"\mathrm{sim}(a,b)=\frac{c(a,b)}{\sqrt{f(a)\,f(b)}}")
        st.latex(r"\mathrm{RRF}(d)=\sum_{m\in\{\mathrm{SBERT},\,\mathrm{CF}\}}\frac{1}{k+\mathrm{rank}_m(d)},\quad k=60")
        st.markdown("#### Known limitations")
        st.markdown(
            "- Recall@10 is low in absolute terms (3.4%) because the data is sparse and there are 77,225 candidates.\n"
            "- Only the last item of a user's history is used as the query.\n"
            "- Rarely bought items (about one third of the catalogue) have weak collaborative evidence.\n"
            "- A GRU sequential model was tried but not adopted (Recall@10 of 0.0 within the available resources)."
        )

st.markdown("---")
st.caption("Office Products Recommender · SBERT + FAISS + Collaborative Filtering + Reciprocal Rank Fusion")
