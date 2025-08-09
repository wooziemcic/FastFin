from nlp.topics import enrich_with_topics
import streamlit as st
from tickers import tickers
from streamlit.components.v1 import html
from nlp.ingest import fetch_news_bundle
from nlp.relevance import enrich_with_relevance
from datetime import datetime, timezone
from nlp.sentiment import SentimentEngine
from nlp.aggregate import score_items, aggregate


# Page config
st.set_page_config(
    page_title="FastFin - Instant Risk Indicator",
    page_icon="",
    layout="wide"
)

# ----- Helpers -----
def gauge_html(label: str, avg_score: float) -> str:
    """
    Centered semicircle gauge (no iframe needed).
    CSS animates the needle from -90° to target angle.
    """
    s = max(-1.0, min(1.0, avg_score))
    angle = s * 90.0
    color_map = {"Buy": "#00C853", "Hold": "#FFD600", "Sell": "#D50000"}
    color = color_map.get(label, "#999")

    return f"""
    <style>
      .ff-wrap {{
        width: 100%;
        display: flex;
        justify-content: center;
        align-items: flex-start;
        margin: 0;
      }}
      .ff-gauge-box {{
        width: min(82vw, 680px);
        margin: 0 auto;
      }}
      .ff-gauge {{
        position: relative;
        width: 100%;
        aspect-ratio: 2 / 1;                /* perfect semicircle */
        border-top-left-radius: 1000px;
        border-top-right-radius: 1000px;
        overflow: hidden;
        background:
          conic-gradient(
            from 180deg,
            #D50000 0deg 45deg,    /* strong sell */
            #FF6E63 45deg 75deg,   /* weak sell */
            #FFD54F 75deg 105deg,  /* hold */
            #64B5F6 105deg 135deg, /* weak buy */
            #00C853 135deg 180deg  /* strong buy */
          );
        border: 10px solid #111;
        box-shadow: 0 2px 14px rgba(0,0,0,0.15);
      }}

      /* Needle (body + tip). Tip overlaps body to avoid any white seam. */
      .ff-needle {{
        position: absolute; left: 50%; bottom: 0;
        width: 8px; height: 62%;
        background: #fff; border-radius: 2px;
        transform-origin: bottom center;
        transform: translateX(-50%) rotate(-90deg);  /* start far left */
        animation: sweep 900ms ease-out forwards;
      }}
      .ff-needle::after {{
        content: "";
        position: absolute; left: 50%; top: -18%;
        transform: translateX(-50%);
        border-left: 12px solid transparent;
        border-right: 12px solid transparent;
        border-bottom: 46px solid #fff;            /* pointy tip */
      }}
      @keyframes sweep {{
        from {{ transform: translateX(-50%) rotate(-90deg); }}
        to   {{ transform: translateX(-50%) rotate({angle}deg); }}
      }}

      .ff-knob {{
        position: absolute; left: 50%; bottom: 0;
        transform: translate(-50%, 50%);
        width: 30px; height: 30px; background: #111; border-radius: 50%;
        border: 3px solid #fff;
      }}

      .ff-label {{
        text-align:center; color:{color};
        font: 800 64px/1.08 system-ui,-apple-system,Segoe UI,Roboto,Arial;
        margin: 10px 0 0 0;
      }}
      .ff-sub {{
        text-align:center; color:#666;
        font: 400 16px/1.3 system-ui,-apple-system,Segoe UI,Roboto,Arial;
        margin: 4px 0 0 0;            /* tighten; no bottom margin */
        padding: 0;
      }}
    </style>

    <div class="ff-wrap">
      <div class="ff-gauge-box">
        <div class="ff-gauge">
          <div class="ff-needle"></div>
          <div class="ff-knob"></div>
        </div>
        <div class="ff-label">{label}</div>
        <div class="ff-sub">Average Sentiment Score: {avg_score:.3f}</div>
      </div>
    </div>
    """

def time_ago(iso_utc: str) -> str:
    try:
        dt = datetime.strptime(iso_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return ""
    delta = datetime.now(tz=timezone.utc) - dt
    sec = int(delta.total_seconds())
    if sec < 60: return f"{sec}s ago"
    mins = sec // 60
    if mins < 60: return f"{mins}m ago"
    hrs = mins // 60
    if hrs < 24: return f"{hrs}h ago"
    days = hrs // 24
    return f"{days}d ago"

# ----- Data -----
ticker_list = list(tickers.keys())
company_map = tickers

# ----- UI -----
st.markdown("<h1 style='text-align:center;'>FastFin</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center;'>Your Fastest Signal to Buy, Hold, or Sell</h3>", unsafe_allow_html=True)
st.markdown("---")

selected_ticker = st.selectbox(
    "Select a Company Ticker:",
    ticker_list,
    format_func=lambda x: company_map[x]
)

sent_engine = SentimentEngine(use_finbert=True, cache_ttl_minutes=60)

st.markdown(
    f"<h2 style='text-align:center;'>Risk Indicator for: {company_map[selected_ticker]} ({selected_ticker})</h2>",
    unsafe_allow_html=True
)

# Reserve the top spot for the gauge (centered)
gauge_slot = st.empty()
with gauge_slot.container():
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        st.markdown(
            "<div style='font-size:48px; text-align:center; color:gray;'>Calculating…</div>",
            unsafe_allow_html=True
        )

st.markdown("---")
st.markdown("### Latest News")

# Fetch, normalize, deduplicate, cache
news_items = fetch_news_bundle(selected_ticker, per_source=5, cache_ttl_minutes=5)

# Enrich with relevance and filter
company_name = company_map[selected_ticker]
relevant_items = enrich_with_relevance(news_items, company_name, selected_ticker, threshold=0.50)
relevant_items = enrich_with_topics(relevant_items)

# --- Weighted scoring & aggregation ---
scored = score_items(relevant_items, sent_engine)
agg = aggregate(scored)

final_label = agg["final_label"]
final_score = agg["final_score"]     # -1..+1
confidence = agg["confidence"]       # 0..100

# ---- Quick UI table (overview) ----
if relevant_items:
    import pandas as pd
    # Instead of iterating relevant_items, iterate 'scored'
    table_rows = []
    for x in scored:
        table_rows.append({
            "Publisher": x.publisher,
            "Time": time_ago(x.published_at),
            "Topic Guess": ", ".join(x.topics) if x.topics else "",
            "Relevance": round(x.relevance, 2),
            "Polarity": round(x.polarity, 3),
            "Weight": round(x.weight, 3),
            "Weighted": round(x.weighted_score, 3),
            "Title": x.title,
            "Link": x.link,
        })
    df = pd.DataFrame(table_rows)
    # Make Title clickable (Streamlit supports markdown links in st.markdown; for dataframe we keep a separate column)
    st.markdown("#### Headlines (filtered for relevance)")
    st.dataframe(df[["Publisher", "Time", "Topic Guess", "Relevance", "Title", "Link"]], use_container_width=True, hide_index=True)
else:
    st.info("No clearly relevant headlines found for this ticker in the last fetch.")

st.markdown("---")
st.markdown("### Latest News (by source)")

# Group by source for the detailed sentiment list under the table
sources = {}
for it in relevant_items:
    sources.setdefault(it["source"], []).append(it)

all_titles = []
for source_name, items in sources.items():
    st.markdown(f"**{source_name}:**")
    if not items:
        st.info("No items found.")
        continue

    for it in items:
        title = it["display_title"]
        link = it["url"]
        res = sent_engine.score(title)
        label = res.label
        compound = res.polarity
        all_titles.append(title)
        st.write(f"- [{title}]({link}) — **{label}** (score {compound:.3f})")

# Compute and render gauge at the reserved top spot (unchanged)
if scored:
    gauge_slot.empty()
    with gauge_slot.container():
        left, mid, right = st.columns([1, 2, 1])
        with mid:
            st.markdown(gauge_html(final_label, final_score), unsafe_allow_html=True)
            st.caption(f"Confidence: {confidence:.1f}%  •  Items: {agg['n_items']}")
else:
    gauge_slot.empty()
    with gauge_slot.container():
        left, mid, right = st.columns([1, 2, 1])
        with mid:
            st.markdown(
                "<div style='font-size:48px; text-align:center; color:#a00;'>No headlines found to compute sentiment.</div>",
                unsafe_allow_html=True
            )


