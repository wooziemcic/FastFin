from news_sources.google_rss import get_google_news
from news_sources.bing_rss import get_bing_news
from utils.risk_calculator import analyze_sentiment, aggregate_sentiment
import streamlit as st
from tickers import tickers
from streamlit.components.v1 import html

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

# Fetch news
google_items = get_google_news(selected_ticker, n=3)
bing_items = get_bing_news(selected_ticker, n=3)

sources = [
    ("Google News", google_items),
    ("Bing News", bing_items),
]

all_titles = []
for source_name, items in sources:
    st.markdown(f"**{source_name}:**")
    if not items:
        st.info("No items found.")
        continue

    for it in items:
        title = it["title"]
        link = it["link"]
        sent = analyze_sentiment(title)
        label = sent["buy_hold_sell"]
        compound = sent["compound"]
        all_titles.append(title)
        st.write(f"- [{title}]({link}) — **{label}** (score {compound:.3f})")

# Compute and render gauge at the reserved top spot
if all_titles:
    agg = aggregate_sentiment(all_titles)
    label = agg["buy_hold_sell"]
    avg_score = agg["avg_compound"]

    gauge_slot.empty()
    with gauge_slot.container():
        left, mid, right = st.columns([1, 2, 1])   # middle column is wider
        with mid:
            st.markdown(gauge_html(label, avg_score), unsafe_allow_html=True)
else:
    gauge_slot.empty()
    with gauge_slot.container():
        left, mid, right = st.columns([1, 2, 1])
        with mid:
            st.markdown(
                "<div style='font-size:48px; text-align:center; color:#a00;'>No headlines found to compute sentiment.</div>",
                unsafe_allow_html=True
            )

