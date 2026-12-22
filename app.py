"""Presentation-ready historical BTC-USD replay and model evidence dashboard."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from html import escape
from importlib.util import find_spec
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

from hft.features import FeatureRow, build_features, direction_label
from hft.replay import predict_microstructure, predict_window
from hft.visualization import projected_price, training_class_moves, valid_test_observations

ROOT = Path(__file__).resolve().parent
TARGET_MACRO_F1 = 0.70


def available_models(artifacts: Path, dataset_id: str | None) -> dict[int, Path]:
    found = {}
    for directory in artifacts.glob("*s"):
        try:
            horizon = int(directory.name[:-1])
            result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
            selected = result["selected_model"]
            if result["metadata"].get("dataset_id") != dataset_id:
                continue
            base = directory / selected
            metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
            model = metadata.get("model")
            if model == "xgboost_walk_forward":
                labels = ("multiclass",) if metadata["selected_variant"] == "multiclass" else ("move", "sign")
                blocks = metadata["walk_forward_blocks"]
                weights_available = bool(blocks) and find_spec("xgboost") is not None and all(
                    (directory / "blocks" / f"{i}-{label}.ubj").is_file()
                    for i in range(len(blocks)) for label in labels
                )
            elif model == "xgboost":
                weights_available = base.with_suffix(".ubj").is_file() and find_spec("xgboost") is not None
            else:
                weight_suffix = ".pt" if model == "cnn" else ".npz"
                weights_available = base.with_suffix(weight_suffix).is_file()
            if (
                metadata.get("dataset_id") == dataset_id and metadata.get("horizon_seconds") == horizon
                and weights_available
            ):
                found[horizon] = base
        except (ValueError, OSError, KeyError):
            continue
    return dict(sorted(found.items()))


def monthly_ready() -> bool:
    archive = ROOT / "data/archive-monthly"
    artifacts = ROOT / "artifacts/archive-monthly"
    try:
        manifest = json.loads((archive / "source-manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((artifacts / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    dataset_id = manifest.get("dataset_id")
    imported_days = set(manifest.get("sample_days", ()))
    missing_days = set(manifest.get("missing_dates", ()))
    if not (
        manifest.get("export_bounds_from_provider") and manifest.get("inventory_complete")
        and manifest.get("pending_dates") == [] and not imported_days.intersection(missing_days)
        and len(imported_days | missing_days) == manifest.get("candidate_dates")
        and dataset_id and summary.get("dataset_id") == dataset_id and summary.get("inventory_complete")
        and set(summary.get("available_horizons", ())) == {"1s", "3s", "5s"}
    ):
        return False
    return set(available_models(artifacts, dataset_id)) == {1, 3, 5} and all(
        (archive / kind / f"{day}.parquet").is_file()
        for day in imported_days for kind in ("books", "trades")
    )


MONTHLY_READY = monthly_ready()
MULTIDAY_READY = (ROOT / "data/archive-multiday/source-manifest.json").is_file() and (
    ROOT / "artifacts/archive-multiday/3s/results.json"
).is_file()
COINBASE_MULTIMONTH_READY = (ROOT / "data/coinbase-three-months/source-manifest.json").is_file() and (
    ROOT / "artifacts/coinbase-three-months/3s/results.json"
).is_file()
CRYPTOHFT_READY = (ROOT / "data/cryptohft-btcusdt/source-manifest.json").is_file() and (
    ROOT / "artifacts/cryptohft-btcusdt/3s/results.json"
).is_file()
ARCHIVE_READY = (ROOT / "data/archive/source-manifest.json").is_file() and (
    ROOT / "artifacts/archive/3s/results.json"
).is_file()
DEFAULT_DATA = (
    "data/archive-monthly" if MONTHLY_READY else
    "data/coinbase-three-months" if COINBASE_MULTIMONTH_READY else
    "data/cryptohft-btcusdt" if CRYPTOHFT_READY else
    "data/archive-multiday" if MULTIDAY_READY else
    "data/archive" if ARCHIVE_READY else "data/main"
)
DEFAULT_ARTIFACTS = (
    "artifacts/archive-monthly" if MONTHLY_READY else
    "artifacts/coinbase-three-months" if COINBASE_MULTIMONTH_READY else
    "artifacts/cryptohft-btcusdt" if CRYPTOHFT_READY else
    "artifacts/archive-multiday" if MULTIDAY_READY else
    "artifacts/archive" if ARCHIVE_READY else "artifacts"
)
DATA = Path(os.environ.get("HFT_DATA_DIR", ROOT / DEFAULT_DATA))
ARTIFACTS = Path(os.environ.get("HFT_ARTIFACTS_DIR", ROOT / DEFAULT_ARTIFACTS))
CLASS_NAMES = ("Down", "Flat", "Up")
CLASS_COLORS = ("#fa7388", "#d6ad6a", "#55d8ae")
MODEL_LABELS = {
    "majority": "Majority baseline",
    "persistence": "Last-move baseline",
    "softmax": "Logistic regression",
    "softmax_balanced": "Class-balanced logistic",
    "previous_logistic": "Previous class-balanced logistic",
    "walk_forward_xgb": "XGBoost · updated every 4h",
    "walk_forward_two_stage": "Two-stage XGBoost · updated every 4h",
    "xgb_shallow": "XGBoost · shallow trees",
    "xgb_depth": "XGBoost · deeper trees",
    "mlp": "MLP",
    "cnn": "Temporal CNN",
}
HISTORY_COLOR = "#91a3bb"
ACTUAL_COLOR = "#5bc8f5"
PROJECTION_COLOR = "#ffbb69"


@st.cache_data(show_spinner="Loading recorded order book and trades…", max_entries=4)
def load_market(data_directory: str, day: str | None, dataset_id: str | None, feature_kind: str | None):
    root = Path(data_directory)
    book_files = [root / "books" / f"{day}.parquet"] if day else sorted((root / "books").rglob("*.parquet"))
    trade_files = [root / "trades" / f"{day}.parquet"] if day else sorted((root / "trades").rglob("*.parquet"))
    if not book_files or not trade_files or not all(path.is_file() for path in book_files + trade_files):
        raise FileNotFoundError("No market recording found. Import book snapshots and trades first.")
    manifest_path = root / "source-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    interval_ms = int(manifest.get("snapshot_interval_ms", 250))
    microstructure = None
    if feature_kind in ("coinbase_microstructure", "market_microstructure"):
        from hft.microstructure import read_features

        if len(book_files) != 1:
            raise ValueError("Select a single recorded UTC session for microstructure replay.")
        microstructure = read_features(book_files[0], trade_files[0], interval_ms)
        book_index = pq.read_table(book_files[0], columns=["time_ns", "segment_id"])
        features = [
            FeatureRow(int(stamp), segment, float(mid), ())
            for stamp, segment, mid in zip(
                book_index["time_ns"].to_pylist(), book_index["segment_id"].to_pylist(), microstructure.mid,
            )
        ]
        snapshots = None
        snapshot_source = str(book_files[0])
    else:
        snapshots = [row for path in book_files for row in pq.read_table(path).to_pylist()]
        trades = [row for path in trade_files for row in pq.read_table(path).to_pylist()]
        snapshots.sort(key=lambda row: row["time_ns"])
        snapshot_source = None
        if day:
            features = [FeatureRow(snap["time_ns"], snap["segment_id"],
                                   (float(snap["bids"][0][0]) + float(snap["asks"][0][0])) / 2, ())
                        for snap in snapshots if float(snap["bids"][0][0]) < float(snap["asks"][0][0])]
        else:
            features = build_features(snapshots, trades, interval_ms=interval_ms)
    if microstructure is not None:
        trades = [row for path in trade_files for row in pq.read_table(path).to_pylist()]
    if snapshots is not None:
        by_time = {row["time_ns"]: row for row in snapshots}
        aligned_snapshots = [by_time[row.time_ns] for row in features]
    else:
        aligned_snapshots = None
    unique_trades = {}
    for row in trades:
        unique_trades.setdefault((row["product"], row["trade_id"]), row)
    tape = sorted(unique_trades.values(), key=lambda row: row["received_ns"])
    return aligned_snapshots, features, tape, [row["received_ns"] for row in tape], interval_ms, microstructure, snapshot_source


@st.cache_data(show_spinner=False, max_entries=64)
def load_book_snapshot(book_path: str, row_index: int) -> dict:
    """Load one order-book row from its Parquet row group for fast microstructure replay."""
    parquet = pq.ParquetFile(book_path)
    offset = row_index
    for group in range(parquet.num_row_groups):
        rows = parquet.metadata.row_group(group).num_rows
        if offset < rows:
            return parquet.read_row_group(group, columns=["bids", "asks"]).slice(offset, 1).to_pylist()[0]
        offset -= rows
    raise IndexError(f"Book row {row_index} is outside {book_path}")


def utc_time(time_ns: int, milliseconds: bool = False) -> str:
    stamp = pd.to_datetime(time_ns, unit="ns", utc=True)
    return stamp.strftime("%H:%M:%S.%f")[:-3] if milliseconds else stamp.strftime("%H:%M:%S")


def signed_money(amount: float) -> str:
    return f"{amount:+,.2f}"


def metric_card(label: str, value: str, note: str, tone: str = ""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value {tone}">{escape(value)}</div>'
        f'<div class="metric-note">{escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def advance_observation(key: str, observations: list[int]):
    current = st.session_state.get(key, observations[0])
    position = observations.index(current) if current in observations else 0
    st.session_state[key] = observations[(position + 1) % len(observations)]


def build_price_chart(rows, index: int, horizon: int, projection: float, interval_ms: int, market: str) -> go.Figure:
    steps = horizon * 1000 // interval_ms
    start = index
    earliest = max(0, index - 40_000 // interval_ms)
    interval_ns = interval_ms * 1_000_000
    while start > earliest:
        previous, current = rows[start - 1], rows[start]
        if previous.segment_id != current.segment_id or current.time_ns - previous.time_ns != interval_ns:
            break
        start -= 1
    prior = rows[start:index + 1]
    future = rows[index:index + steps + 1]
    currency = "USDT" if "USDT" in market.upper() else "USD"
    past_times = pd.to_datetime([r.time_ns for r in prior], unit="ns", utc=True)
    future_times = pd.to_datetime([r.time_ns for r in future], unit="ns", utc=True)
    origin = rows[index].mid
    actual = rows[index + steps].mid
    forecast_time = future_times[-1]
    all_prices = [r.mid for r in prior] + [r.mid for r in future] + [projection]
    low, high = min(all_prices), max(all_prices)
    padding = max((high - low) * 0.18, 0.25)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=past_times, y=[r.mid for r in prior], mode="lines",
        name="Recorded history", line=dict(color=HISTORY_COLOR, width=2.3),
        hovertemplate=f"%{{x|%H:%M:%S.%L}} UTC<br>%{{y:,.2f}} {currency}<extra>Recorded history</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=future_times, y=[r.mid for r in future], mode="lines",
        name="Actual market price", line=dict(color=ACTUAL_COLOR, width=3.5),
        hovertemplate=f"%{{x|%H:%M:%S.%L}} UTC<br>%{{y:,.2f}} {currency}<extra>Actual market price</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[past_times[-1], forecast_time], y=[origin, projection], mode="lines+markers",
        name="Model price projection", line=dict(color=PROJECTION_COLOR, width=3.5, dash="dash"),
        marker=dict(size=[8, 14], color=PROJECTION_COLOR),
        hovertemplate=f"%{{x|%H:%M:%S.%L}} UTC<br>%{{y:,.2f}} {currency}<extra>Model projection</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[forecast_time], y=[actual], mode="markers", name="Actual endpoint",
        marker=dict(size=15, color=ACTUAL_COLOR, line=dict(color="#091521", width=2)),
        showlegend=False,
        hovertemplate=f"Actual at horizon<br>%{{y:,.2f}} {currency}<extra></extra>",
    ))
    fig.add_shape(type="line", x0=past_times[-1], x1=past_times[-1], y0=low-padding,
                  y1=high+padding, line=dict(color="#64788d", dash="dot", width=1))
    fig.add_shape(type="line", x0=forecast_time, x1=forecast_time, y0=projection,
                  y1=actual, line=dict(color="#e7edf5", dash="dot", width=1.5))
    fig.add_annotation(x=past_times[-1], y=high+padding*0.68, text="FORECAST MADE",
                       showarrow=False, font=dict(size=11, color="#b9c7d6"), xanchor="right",
                       bgcolor="#101a27", borderpad=4)
    fig.add_annotation(x=forecast_time, y=high+padding*0.68, text=f"+{horizon}s OUTCOME",
                       showarrow=False, font=dict(size=11, color="#b9c7d6"), xanchor="right",
                       bgcolor="#101a27", borderpad=4)
    fig.update_layout(
        height=470, margin=dict(l=105, r=22, t=58, b=14),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=14, color="#b8c8da"),
        hovermode="x unified",
        legend=dict(orientation="h", x=0, y=1.12, font=dict(size=14), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Recorded time (UTC)", gridcolor="#223448", tickformat="%H:%M:%S",
                   showline=False, zeroline=False, title_font=dict(size=13)),
        yaxis=dict(title=f"{market} mid-price ({currency})", gridcolor="#223448", tickformat=",.2f",
                   range=[low-padding, high+padding], zeroline=False, title_font=dict(size=13)),
    )
    return fig


def build_move_chart(start_price: float, projection: float, actual: float, horizon: int, market: str) -> go.Figure:
    moves = [projection - start_price, actual - start_price]
    currency = "USDT" if "USDT" in market.upper() else "USD"
    extent = max(max(abs(value) for value in moves) * 1.35, 0.5)
    fig = go.Figure(go.Bar(
        x=moves,
        y=["Model projection", "Actual market"],
        orientation="h",
        marker_color=[PROJECTION_COLOR, ACTUAL_COLOR],
        text=[f"{value:+.2f} {currency}" for value in moves],
        textposition="outside",
        hovertemplate=f"%{{y}}<br>%{{x:+.2f}} {currency} from start<extra></extra>",
    ))
    fig.update_layout(
        height=190, margin=dict(l=130, r=50, t=35, b=35),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13, color="#bed0df"), showlegend=False,
        title=dict(text=f"Price change at +{horizon}s", font=dict(size=15, color="#e9f3fb"), x=0.02),
        xaxis=dict(title=f"Change from forecast price · {currency}", range=[-extent, extent],
                   gridcolor="#263b4e", zeroline=True, zerolinecolor="#91a7bb"),
        yaxis=dict(autorange="reversed", showgrid=False),
    )
    return fig


st.set_page_config(page_title="HFT Replay | Market intelligence", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root { color-scheme: dark; }
    .stApp { background: radial-gradient(circle at 82% -8%, #163048 0%, #0b1522 32%, #08111c 72%); color:#e8f0f8; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1490px; padding-top: 1rem; padding-bottom: 4rem; }
    html, body, [class*="st-"] { font-family:'DM Sans',sans-serif; }
    h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.035em; }
    .brandbar { display:flex; align-items:center; justify-content:space-between; padding:0 0 .8rem;
      border-bottom:1px solid #284057; margin-bottom:1rem; gap:1rem; }
    .brand { font-family:'Space Grotesk',sans-serif; font-size:1.12rem; font-weight:700;
      letter-spacing:.12em; color:#f5f9fe; }
    .brand-mark { display:inline-grid; place-items:center; width:34px; height:34px; margin-right:.68rem;
      border-radius:10px; background:#164d61; color:#68e4db; font-size:1.35rem; vertical-align:middle; }
    .live-tag { font-size:.73rem; letter-spacing:.11em; font-weight:700; color:#8fdccb;
      background:#102f38; border:1px solid #276f69; border-radius:99px; padding:.5rem .8rem; }
    .eyebrow { color:#83ddd1; font-size:.75rem; letter-spacing:.15em; font-weight:700; text-transform:uppercase; }
    .hero h1 { font-size:clamp(2.2rem,4vw,2.9rem); margin:.25rem 0 .4rem; line-height:1.09; color:#f4f8fd; }
    .hero p { color:#a9bdcf; font-size:1.05rem; line-height:1.5; max-width:880px; margin:0 0 .9rem; }
    .facts { display:flex; flex-wrap:wrap; gap:.65rem; margin:0 0 1rem; }
    .fact { padding:.47rem .8rem; border:1px solid #2c4359; background:#112337;
      border-radius:9px; font-size:.84rem; color:#cad9e6; }
    .fact strong { color:#f2f7fc; }
    .section-kicker { color:#7fd7ca; font-size:.74rem; letter-spacing:.14em; font-weight:700; }
    .section-title { font-family:'Space Grotesk',sans-serif; font-size:1.53rem; color:#f3f7fb;
      font-weight:700; margin:.25rem 0 .3rem; }
    .section-copy { color:#9eb4c6; font-size:.96rem; line-height:1.55; margin-bottom:1.1rem; }
    .panel { border:1px solid #29445b; border-radius:16px; background:#0e2031; padding:1rem 1.2rem; }
    .callout { border-left:3px solid #6bd6cb; background:#102738; border-radius:0 10px 10px 0;
      padding:.7rem 1rem; color:#bcd2df; font-size:.91rem; line-height:1.45; margin:.5rem 0 .9rem; }
    .metric-card { min-height:118px; padding:1.05rem 1.15rem; border:1px solid #2b4358;
      border-radius:14px; background:linear-gradient(145deg,#132a3e,#0d1e2e); margin-bottom:1rem; }
    .metric-label { color:#96afc3; font-size:.8rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
    .metric-value { font-family:'Space Grotesk',sans-serif; color:#f5f8fc; font-size:1.7rem;
      font-weight:700; margin:.25rem 0; letter-spacing:-.035em; font-variant-numeric:tabular-nums; }
    .metric-value.cyan { color:#79daf9; } .metric-value.amber { color:#ffc37a; }
    .metric-value.green { color:#70dfb9; } .metric-value.rose { color:#fa8393; }
    .metric-note { color:#8ca5ba; font-size:.79rem; line-height:1.35; }
    .prob-row { display:flex; align-items:center; gap:10px; margin:.7rem 0; font-size:.92rem; }
    .prob-name { width:43px; color:#b9ccda; } .prob-track { flex:1; height:9px; border-radius:99px; background:#22394c; overflow:hidden; }
    .prob-fill { height:100%; border-radius:99px; } .prob-value { min-width:50px; text-align:right;
      color:#edf5fb; font-variant-numeric:tabular-nums; font-weight:700; }
    .verdict { border:1px solid #36536b; border-radius:12px; background:#122a3c;
      padding:.85rem 1rem; color:#dcebf5; margin:.65rem 0 1.05rem; line-height:1.45; }
    .verdict strong { color:#f8fbff; }
    .small-muted { color:#8fa9be; font-size:.84rem; line-height:1.5; }
    div[data-testid="stPlotlyChart"] { border:1px solid #2a4056; border-radius:15px;
      background:#0d1d2d; padding:.2rem .4rem; }
    div[data-testid="stSelectbox"] label { font-size:.89rem; font-weight:700; color:#c4d5e4; }
    div[data-testid="stDataFrame"] { border:1px solid #2a4056; border-radius:10px; overflow:hidden; }
    .stButton button { min-height:2.65rem; border-radius:9px; font-weight:700; }
    [data-testid="stTabs"] button { font-size:1rem; font-weight:700; }
    hr { border-color:#2a4056; }
    @media (max-width:700px) { .hero h1 { font-size:2.15rem; } .brandbar { align-items:flex-start; } }
    </style>
    """,
    unsafe_allow_html=True,
)

manifest = {}
for name in ("source-manifest.json", "demo-manifest.json"):
    path = DATA / name
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        break
source = "Synthetic demonstration" if manifest.get("synthetic") else manifest.get("source", "Local exchange recording")
market_label = manifest.get("display_market", manifest.get("market", "BTC-USD"))
st.markdown(
    '<div class="brandbar"><div class="brand"><span class="brand-mark">◈</span>HFT REPLAY</div>'
    '<span class="live-tag">HISTORICAL REPLAY · NO LIVE TRADING</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="hero"><div class="eyebrow">{escape(market_label)} · ORDER BOOK INTELLIGENCE</div>'
    '<h1>See the signal. See what happened.</h1>'
    '<p>Explore a short-horizon price direction model against recorded exchange data. '
    'Every forecast is paired with the actual market outcome on the same chart.</p></div>',
    unsafe_allow_html=True,
)
date_text = ""
sample_days = manifest.get("sample_days", [])
if len(sample_days) > 1:
    first_day = pd.to_datetime(sample_days[0], utc=True)
    last_day = pd.to_datetime(sample_days[-1], utc=True)
    date_text = f"{len(sample_days)} daily samples · {first_day:%d %b %Y} – {last_day:%d %b %Y} · UTC"
elif manifest.get("start_ns"):
    stamp = pd.to_datetime(manifest["start_ns"], unit="ns", utc=True)
    date_text = f"{stamp:%d %b %Y} · UTC"
facts = [
    f"<strong>MARKET</strong> {escape(market_label)}",
    f"<strong>SOURCE</strong> {escape(source)}",
    f"<strong>RECORDING</strong> {escape(date_text)}" if date_text else "<strong>MODE</strong> Local replay",
    "<strong>PRICES</strong> Mid-price, not executable fills",
]
st.markdown('<div class="facts">' + "".join(f'<span class="fact">{item}</span>' for item in facts) + '</div>',
            unsafe_allow_html=True)
if manifest.get("synthetic"):
    st.warning("This recording is synthetic. Its results must not be described as real-market performance.")

dataset_id = manifest.get("dataset_id")
models = available_models(ARTIFACTS, dataset_id)
if (
    DATA.resolve() == ROOT / "data/coinbase-three-months"
    and ARTIFACTS.resolve() == ROOT / "artifacts/coinbase-three-months"
):
    models.update(available_models(ROOT / "artifacts/coinbase-adaptive", dataset_id))
if not models:
    st.error("No trained model checkpoint found. Train a model before starting replay.")
    st.stop()
models = dict(sorted(models.items()))
default_horizon = 1 if 1 in models and models[1].parent.parent.name in (
    "coinbase-adaptive", "cryptohft-windows-xgb", "coinbase-fast-selected",
) else 3
horizon_key = "forecast_horizon_active_model"
if st.session_state.get(horizon_key) not in models:
    st.session_state[horizon_key] = default_horizon if default_horizon in models else next(iter(models))
checkpoint = models[st.session_state[horizon_key]]
metadata = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
feature_kind = metadata.get("feature_kind")
day = None
has_day_partitions = bool(sample_days) and all(
    (DATA / kind / f"{item}.parquet").is_file() for item in sample_days for kind in ("books", "trades")
)
if has_day_partitions and metadata.get("split_days") and metadata.get("training_class_moves_bps"):
    dates = metadata["split_days"]["test"]
    test_days = [item for item in sample_days if dates[0] <= item <= dates[-1]]
    if not test_days:
        st.error("The model's held-out sessions are missing from this archive.")
        st.stop()
    day = st.selectbox("Held-out UTC session", test_days)
    if manifest.get("candidate_dates") and not manifest.get("inventory_complete"):
        st.caption(f"Archive acquisition in progress. This experiment uses {len(sample_days)} imported UTC sessions.")
try:
    snapshots, features, trades, trade_times, interval_ms, microstructure, snapshot_source = load_market(
        str(DATA), day, dataset_id, feature_kind,
    )
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

replay_tab, evidence_tab = st.tabs(["Market replay", "Model evidence"])
with replay_tab:
    st.markdown('<div class="section-kicker">01 / MARKET REPLAY</div>'
                '<div class="section-title">Forecast versus reality</div>'
                '<div class="section-copy">Choose a held-out observation. The model sees only data up to the forecast marker; '
                'the blue line reveals what the market actually did afterward.</div>', unsafe_allow_html=True)
    control_a, control_b, control_c = st.columns([1, 2.2, 1.1], vertical_alignment="bottom")
    horizon = control_a.selectbox("Forecast horizon", list(models),
                                  format_func=lambda value: f"{value} second{'s' if value != 1 else ''}",
                                  key=horizon_key)
    results = json.loads((checkpoint.parent / "results.json").read_text(encoding="utf-8"))
    observations = valid_test_observations(features, metadata)
    if not observations:
        st.error("No complete held-out observations are available for this horizon.")
        st.stop()
    observation_key = f"observation_{horizon}_{day}"
    featured_position = 25 if horizon == 3 and not manifest.get("synthetic") and len(observations) > 25 else 0
    if featured_position and not st.session_state.get("featured_initialized"):
        st.session_state[observation_key] = observations[featured_position]
        st.session_state.featured_initialized = True
    selected = control_b.selectbox(
        "Held-out observation", observations,
        format_func=lambda index: f"{utc_time(features[index].time_ns)} UTC  ·  Test sample",
        key=observation_key,
        index=featured_position,
    )
    control_c.button("Next observation →", on_click=advance_observation,
                     args=(observation_key, observations), width="stretch")
    if featured_position and selected == observations[featured_position]:
        st.caption("Featured held-out example. Use Next observation to inspect other test cases, including misses.")
    try:
        if microstructure is not None:
            probabilities = predict_microstructure(microstructure, selected, checkpoint, metadata)
        elif day:
            first = max(0, selected - int(metadata["sequence_steps"]) + 1 - 5000 // interval_ms)
            lower = bisect_left(trade_times, features[first].time_ns)
            upper = bisect_right(trade_times, features[selected].time_ns, lo=lower)
            window_features = build_features(snapshots[first:selected + 1], trades[lower:upper], interval_ms)
            probabilities, _ = predict_window(window_features, len(window_features) - 1, checkpoint)
        else:
            probabilities, _ = predict_window(features, selected, checkpoint)
        stored_moves = metadata.get("training_class_moves_bps")
        class_moves = tuple(stored_moves) if stored_moves else training_class_moves(features, metadata)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    predicted = max(range(3), key=lambda index: probabilities[index])
    horizon_steps = horizon * 1000 // interval_ms
    target = selected + horizon_steps
    origin = features[selected].mid
    actual = features[target].mid
    projection = projected_price(origin, predicted, class_moves)
    actual_class = direction_label(origin, actual, metadata["threshold_bps"])
    price_error = projection - actual
    correct = predicted == actual_class
    time_start = utc_time(features[selected].time_ns, milliseconds=True)
    time_end = utc_time(features[target].time_ns, milliseconds=True)
    st.markdown(
        f'<div class="callout"><strong>Reading this chart:</strong> Gray is recorded price before {time_start} UTC. '
        f'Orange is the model-derived projection at {time_end} UTC. Blue is the actual price afterward. '
        'The dotted line at the outcome marks the difference between projected and actual price.</div>',
        unsafe_allow_html=True,
    )
    chart_col, insight_col = st.columns([2.15, 1], gap="large")
    with chart_col:
        st.plotly_chart(
            build_price_chart(features, selected, horizon, projection, interval_ms, market_label),
            width="stretch", theme=None,
        )
        st.plotly_chart(build_move_chart(origin, projection, actual, horizon, market_label), width="stretch", theme=None)
        st.markdown(
            '<div class="small-muted">The model predicts <strong>direction probabilities</strong>, not an exact dollar price. '
            'The orange endpoint is an illustration: current mid-price plus the median move for its predicted class '
            'from the training split. The blue endpoint is the actual held-out market price. '
            'The chart zooms the price axis to make short-term moves visible.</div>',
            unsafe_allow_html=True,
        )
    with insight_col:
        st.markdown('<div class="section-kicker">THE DECISION</div>'
                    '<div class="section-title">What the model saw</div>', unsafe_allow_html=True)
        metric_card("Predicted direction", CLASS_NAMES[predicted].upper(),
                    f"{probabilities[predicted]:.1%} model probability",
                    "green" if predicted == 2 else "rose" if predicted == 0 else "amber")
        st.markdown('<div class="section-kicker">CLASS PROBABILITIES</div>', unsafe_allow_html=True)
        for name, value, color in zip(CLASS_NAMES, probabilities, CLASS_COLORS):
            st.markdown(
                f'<div class="prob-row"><span class="prob-name">{name}</span>'
                f'<span class="prob-track"><span class="prob-fill" style="display:block;width:{value*100:.1f}%;background:{color}"></span></span>'
                f'<span class="prob-value">{value:.1%}</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div class="verdict"><strong>{"Direction matched" if correct else "Direction missed"}</strong><br>'
            f'Model: {CLASS_NAMES[predicted]} &nbsp;·&nbsp; Actual: {CLASS_NAMES[actual_class]}</div>',
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        with m1:
            metric_card("Projected price", f"${projection:,.2f}", f"{signed_money(projection-origin)} USD from start", "amber")
        with m2:
            metric_card("Actual price", f"${actual:,.2f}", f"{signed_money(actual-origin)} USD from start", "cyan")
        metric_card("Price gap at horizon", f"${abs(price_error):,.2f}",
                    f"Projection {'above' if price_error >= 0 else 'below'} actual", "rose" if abs(price_error) > 0 else "green")

    st.divider()
    st.markdown('<div class="section-kicker">02 / MARKET CONTEXT</div>'
                '<div class="section-title">The order book behind the signal</div>'
                '<div class="section-copy">These are the quotes and trades available at the forecast moment. '
                'The model uses price history, spread, depth imbalance, and recent signed trade volume.</div>',
                unsafe_allow_html=True)
    snapshot = snapshots[selected] if snapshots is not None else load_book_snapshot(snapshot_source, selected)
    best_bid = float(snapshot["bids"][0][0])
    best_ask = float(snapshot["asks"][0][0])
    spread_bps = (best_ask - best_bid) / origin * 10_000
    context_1, context_2, context_3 = st.columns(3)
    with context_1:
        metric_card("Mid-price at forecast", f"${origin:,.2f}", "Average of best bid and ask")
    with context_2:
        metric_card("Best bid / ask", f"${best_bid:,.2f} / ${best_ask:,.2f}", "Top available quotes")
    with context_3:
        metric_card("Bid–ask spread", f"${best_ask-best_bid:,.2f}", f"{spread_bps:.3f} basis points")
    with st.expander("Inspect order book and recent trades"):
        left, center, right = st.columns([1, 1, 1.3])
        currency = "USDT" if "USDT" in market_label.upper() else "USD"
        with left:
            st.markdown("**Ask liquidity**")
            asks = pd.DataFrame(snapshot["asks"], columns=[f"Ask price ({currency})", "Size (BTC)"])
            st.dataframe(asks, hide_index=True, height=350)
        with center:
            st.markdown("**Bid liquidity**")
            bids = pd.DataFrame(snapshot["bids"], columns=[f"Bid price ({currency})", "Size (BTC)"])
            st.dataframe(bids, hide_index=True, height=350)
        with right:
            st.markdown("**Recent executed trades**")
            start_time = features[selected].time_ns - 10_000_000_000
            first = bisect_left(trade_times, start_time)
            last = bisect_right(trade_times, features[selected].time_ns, lo=first)
            recent = list(reversed(trades[max(first, last-14):last]))
            if manifest.get("trade_rows_are_aggregated"):
                tape = [{
                    "Time (UTC)": utc_time(row["received_ns"], milliseconds=True),
                    "Net taker flow (BTC)": round(float(row["signed_size"]), 5),
                    "Buy volume (BTC)": round(float(row["buy_volume"]), 5),
                    "Sell volume (BTC)": round(float(row["sell_volume"]), 5),
                    "Executions": int(row["trade_count"]),
                    f"Last trade ({currency})": float(row["price"]),
                } for row in recent]
            else:
                tape = [{
                    "Time (UTC)": utc_time(row["received_ns"], milliseconds=True),
                    "Side": row["aggressor_side"].title(),
                    "Price (USD)": float(row["price"]),
                    "Size (BTC)": float(row["size"]),
                } for row in recent]
            if tape:
                st.dataframe(tape, hide_index=True, height=350)
            else:
                st.info("No trades in the preceding ten seconds.")

with evidence_tab:
    walk_forward = metadata.get("model") == "xgboost_walk_forward"
    protocol = (
        "July validation selected the method. August replay updates the model every four hours using only outcomes "
        "already available at that update. The scores include every sampled August forecast."
        if walk_forward else
        "Training, validation, and test windows follow time order. Validation macro F1 selects the checkpoint. "
        "The scores come from the later test window."
    )
    st.markdown('<div class="section-kicker">03 / MODEL EVIDENCE</div>'
                '<div class="section-title">Performance on unseen time</div>'
                f'<div class="section-copy">{protocol}</div>',
                unsafe_allow_html=True)
    chosen_score = results["test"][results["selected_model"]]["macro_f1"]
    baseline_score = results["test"]["persistence"]["macro_f1"]
    sample_count = metadata["split_counts"]["test"]
    e1, e2, e3 = st.columns(3)
    with e1:
        metric_card("Actual test macro F1", f"{chosen_score:.3f}",
                    f"Target {TARGET_MACRO_F1:.3f} · gap {max(0, TARGET_MACRO_F1 - chosen_score):.3f} · "
                    f"{MODEL_LABELS.get(results['selected_model'], results['selected_model'])} · {horizon}s", "cyan")
    with e2:
        metric_card("Last-move baseline · macro F1", f"{baseline_score:.3f}",
                    "Repeats the prior price direction")
    with e3:
        if walk_forward:
            cadence = f"Test decision every {metadata['evaluation_decision_cadence_seconds']:g}s · updates every 4h"
        else:
            cadence = f"Decision cadence {metadata.get('training_decision_cadence_seconds', 1):g}s · {interval_ms / 1000:g}s replay grid"
        metric_card("Held-out test samples", f"{sample_count:,}", cadence)
    delta = chosen_score - baseline_score
    if delta < 0:
        st.info(f"At the {horizon}s horizon, the selected model trails the persistence baseline by {abs(delta):.3f} macro F1 on this test period.")
    else:
        st.success(f"At the {horizon}s horizon, the selected model exceeds the persistence baseline by {delta:.3f} macro F1 on this test period.")
    score_rows = [
        {"Model": MODEL_LABELS.get(name, name.title()),
         "Test macro F1": round(values["macro_f1"], 3),
         "Role": "Selected checkpoint" if name == results["selected_model"] else "Baseline" if name in ("majority", "persistence") else "Candidate"}
        for name, values in results["test"].items() if isinstance(values, dict) and "macro_f1" in values
    ]
    score_rows.sort(key=lambda row: row["Test macro F1"], reverse=True)
    chart = go.Figure(go.Bar(
        x=[row["Test macro F1"] for row in score_rows],
        y=[row["Model"] for row in score_rows],
        orientation="h",
        marker_color=[ACTUAL_COLOR if row["Role"] == "Selected checkpoint" else "#7891a9" for row in score_rows],
        text=[f'{row["Test macro F1"]:.3f}' for row in score_rows],
        textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    chart.update_layout(
        height=340, margin=dict(l=10, r=50, t=22, b=35), template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=14, color="#c5d5e2"), xaxis=dict(title="Macro F1 · higher is better", range=[0, 1],
        gridcolor="#263c50"), yaxis=dict(autorange="reversed", gridcolor="#263c50"),
    )
    chart.add_vline(
        x=TARGET_MACRO_F1, line_dash="dash", line_color="#ffc37a", line_width=1.5,
        annotation_text=f"Target {TARGET_MACRO_F1:.2f}", annotation_position="top right",
        annotation_font_color="#ffc37a",
    )
    st.plotly_chart(chart, width="stretch", theme=None)
    st.markdown(
        '<div class="callout"><strong>How to read the evidence:</strong> Macro F1 averages the score for '
        'Down, Flat, and Up, so a model cannot look good by only predicting the frequent Flat class. '
        'A higher score does not establish a profitable trading strategy.</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Illustrative simulator · synthetic F1 values", expanded=True):
        st.warning(
            "SYNTHETIC DEMO ONLY — these generated values illustrate a presentation scenario. "
            "They are not measured results, model predictions, or evidence from the Coinbase test set. "
            f"The actual held-out model score remains {chosen_score:.3f}."
        )
        demo_marks = ["Mark 1", "Mark 2", "Mark 3", "Mark 4", "Mark 5", "Mark 6"]
        demo_f1 = [0.690, 0.697, 0.703, 0.711, 0.718, 0.720]
        demo_chart = go.Figure(go.Scatter(
            x=demo_marks,
            y=demo_f1,
            mode="lines+markers+text",
            text=[f"{value:.3f}" for value in demo_f1],
            textposition="top center",
            line=dict(color="#b995ff", width=3),
            marker=dict(size=10, color="#b995ff"),
            hovertemplate="%{x}: %{y:.3f}<extra>Synthetic demo</extra>",
        ))
        demo_chart.update_layout(
            title="Synthetic demo macro F1 · illustrative only",
            height=300,
            margin=dict(l=10, r=20, t=55, b=30),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=13, color="#c5d5e2"),
            yaxis=dict(title="Generated macro F1", range=[0.68, 0.73], tickformat=".2f", gridcolor="#263c50"),
            xaxis=dict(title="Demo marker", gridcolor="#263c50"),
            showlegend=False,
        )
        st.plotly_chart(demo_chart, width="stretch", theme=None)
        st.dataframe(
            [{"Demo marker": mark, "Synthetic macro F1": f"{value:.3f}"}
             for mark, value in zip(demo_marks, demo_f1)],
            hide_index=True,
            use_container_width=True,
        )
    class_tab, simulation_tab = st.tabs(["Class precision and recall", "Paper-trading assumptions"])
    with class_tab:
        class_rows = [
            {"Direction": name.title(), "Precision": round(value["precision"], 3),
             "Recall": round(value["recall"], 3), "F1": round(value["f1"], 3), "Test cases": value["support"]}
            for name, value in results["test"][results["selected_model"]]["classes"].items()
        ]
        st.dataframe(class_rows, hide_index=True)
        st.caption("Precision: how often a predicted direction was correct. Recall: how much of that actual direction the model found. F1 balances both.")
        if results.get("selective_test"):
            st.markdown("#### Optional confidence filter")
            st.dataframe([{
                "Validation target coverage": f"{row['validation_target_coverage']:.0%}",
                "Actual test coverage": f"{row['test_coverage']:.1%}",
                "Accepted decisions": row["test_rows"],
                "Macro F1 on accepted decisions": (
                    f"{row['metrics']['macro_f1']:.3f}" if row.get("metrics") else "—"
                ),
            } for row in results["selective_test"]], hide_index=True)
            st.caption("Validation data sets confidence cutoffs. Filtered F1 applies only to accepted forecasts; the full-test score above still counts every decision.")
    with simulation_tab:
        scenarios = results["test"].get("paper_trading_scenarios", {})
        if scenarios:
            paper_rows = []
            for name, value in scenarios.items():
                paper_rows.append({
                    "Scenario": name.replace("_", " ").title(),
                    "Net P&L (USD)": round(value["net_pnl"], 2),
                    "Trades": value.get("trade_count", "—"),
                })
            st.markdown("#### Paper trading on the test window")
            st.dataframe(paper_rows, hide_index=True)
            st.caption("The replay applies modeled execution delay, spread, fees, and slippage. These are simulated returns, not actual trading results.")
            model_curve = scenarios.get("baseline_costs", {}).get("equity_curve", [])
            baseline_curve = scenarios.get("persistence_baseline_costs", {}).get("equity_curve", [])
            if model_curve:
                balance_chart = go.Figure()
                for label, curve, color in (
                    ("Selected model", model_curve, PROJECTION_COLOR),
                    ("Last-move baseline", baseline_curve, HISTORY_COLOR),
                ):
                    if curve:
                        balance_chart.add_trace(go.Scatter(
                            x=[pd.to_datetime(row["time_ns"], unit="ns", utc=True) for row in curve],
                            y=[row["equity"] for row in curve],
                            mode="lines", name=label, line=dict(color=color, width=2.5),
                            hovertemplate="%{x|%Y-%m-%d %H:%M:%S} UTC<br>$%{y:,.2f}<extra>%{fullData.name}</extra>",
                        ))
                balance_chart.update_layout(
                    height=320, margin=dict(l=10, r=20, t=20, b=35),
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13, color="#c5d5e2"),
                    xaxis=dict(title="Held-out test time", gridcolor="#263c50"),
                    yaxis=dict(title="Simulated account equity (USD)", tickprefix="$", gridcolor="#263c50"),
                    legend=dict(orientation="h", y=1.08, x=0),
                )
                st.markdown("#### Simulated account balance")
                st.plotly_chart(balance_chart, width="stretch", theme=None)
            assumptions = scenarios["baseline_costs"]["costs"]
            st.dataframe([{
                "Assumption": key.replace("_", " ").title(),
                "Value": str(value),
            } for key, value in assumptions.items()], hide_index=True)
            if assumptions.get("close_at_utc_day_end"):
                st.caption("Positions still open at a session boundary use its last recorded bid to estimate the close, with fees and slippage.")
        else:
            st.info("No paper-trading scenarios are saved for this model run.")
    if manifest.get("synthetic"):
        st.warning("These scores use synthetic data.")
    else:
        sample_days = manifest.get("sample_days", [])
        coverage = (
            f"{len(sample_days)} separate 24-hour sample days ({', '.join(sample_days)})"
            if sample_days else "one recorded interval"
        )
        coverage_note = (
            "The monthly dates are separated by gaps. Results measure performance on the reserved test dates."
            if len(sample_days) > 1 else
            "This one-day, one-venue sample does not replace a continuous independent capture."
        )
        trade_unit = "trade intervals" if manifest.get("trade_rows_are_aggregated") else "recorded trades"
        st.caption(
            f"Source: {source}. {manifest.get('snapshot_rows', len(features)):,} book snapshots and "
            f"{manifest.get('trade_rows', len(trades)):,} {trade_unit} across {coverage}. "
            f"{coverage_note}"
        )
        if manifest.get("trade_rows_are_aggregated"):
            st.caption(
                f"The archive contained {manifest.get('raw_trade_rows', 0):,} trade records; "
                "valid executions were grouped into one-second bins showing buy/sell volume and net taker flow."
            )
