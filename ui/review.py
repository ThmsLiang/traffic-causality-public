#!/usr/bin/env python3
"""
ui/review.py  –  Streamlit reviewer for causal‑pair candidates
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import folium
from streamlit_folium import st_folium

import sys
from pathlib import Path
import importlib

ROOT = Path(__file__).resolve().parents[1]  # {project}/random_forest
if ROOT not in sys.path:  # avoid duplicates on rerun
    sys.path.append(str(ROOT))

from src import update_model
from src import impact_calculator
import src.train_classifier as tc

# Force reload modules to get latest code
importlib.reload(update_model)
importlib.reload(tc)

# ─── paths ──────────────────────────────────────────────────────────────────────

WORKDIR = Path(__file__).resolve().parents[1] / "workdir"
WORKDIR.mkdir(exist_ok=True)

DATA_DIR = Path("data")
PAIR_FILE = WORKDIR / "pair_scores.parquet"
META_FILE = DATA_DIR / "d07_text_meta_2023_12_22.txt"
SEED_LABELS = WORKDIR / "labels_seed.csv"
NEW_LABELS = WORKDIR / "labels_new.csv"


# ─── load data (cached) ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_pair_scores():
    return pd.read_parquet(PAIR_FILE)


@st.cache_data(show_spinner=False)
def load_meta():
    meta = pd.read_csv(
        META_FILE,
        sep="\t",
        usecols=["ID", "Fwy", "Dir", "Latitude", "Longitude"],
        dtype={
            "ID": int,
            "Fwy": str,
            "Dir": str,
            "Latitude": float,
            "Longitude": float,
        },
    )
    return meta.set_index("ID")


def get_direction_arrow(direction):
    """Convert direction code to arrow indicating traffic flow direction."""
    direction_map = {
        "N": "↑",  # North
        "S": "↓",  # South
        "E": "→",  # East
        "W": "←",  # West
        "NE": "↗",  # Northeast
        "NW": "↖",  # Northwest
        "SE": "↘",  # Southeast
        "SW": "↙",  # Southwest
    }
    return direction_map.get(
        str(direction).upper(), "•"
    )  # Default to bullet if unknown


def format_station_info(station_id, meta, role=""):
    """Format station display with ID, direction arrow, and role label."""
    if station_id not in meta.index:
        return f"{int(station_id)} {role}"

    station_info = meta.loc[station_id]
    direction_arrow = get_direction_arrow(station_info["Dir"])

    role_label = f" ({role})" if role else ""
    return f"{int(station_id)} {direction_arrow}{role_label}"


@st.cache_data(show_spinner=False, ttl=300)  # Cache for 5 minutes
def get_impact_ranked_batch(pairs_df, candidate_pool_size, batch_size, lambda_w):
    """Cached version of impact calculation to prevent re-runs."""
    try:
        # First filter by traditional uncertainty for computational efficiency
        pairs_df["priority"] = (
            lambda_w * pairs_df["uncert"] + (1 - lambda_w) * pairs_df["score"]
        )
        top_candidates = pairs_df.nlargest(candidate_pool_size, "priority")

        # Load full feature+label dataset for impact calculation
        full_df = tc.merge_feats_labels()

        # Get impact-ranked pairs
        batch = impact_calculator.get_impact_ranked_pairs(
            top_candidates,
            full_df,
            candidate_size=candidate_pool_size,
            final_size=batch_size,
        )
        return batch, None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def load_existing_labels():
    dfs = []
    if SEED_LABELS.exists():
        dfs.append(pd.read_csv(SEED_LABELS, dtype={"src": int, "dst": int, "lag": int}))
    if NEW_LABELS.exists():
        dfs.append(pd.read_csv(NEW_LABELS, dtype={"src": int, "dst": int, "lag": int}))
    return (
        pd.concat(dfs, ignore_index=True)
        if dfs
        else pd.DataFrame(columns=["src", "dst", "lag"])
    )


def main():
    """Main Streamlit UI function."""
    pairs_df = load_pair_scores()[
        ["src", "dst", "lag", "net_miles", "pc", "score", "uncert"]
    ]  # include new cols
    meta = load_meta()
    already = load_existing_labels()

    # ─── sidebar controls ───────────────────────────────────────────────────────
    st.sidebar.header("Review settings")
    batch_size = st.sidebar.slider("Batch size", 1, 50, 1, step=1)
    lambda_w = st.sidebar.slider(
        "Uncertainty weight λ (0 = score‑only, 1 = uncert‑only)", 0.0, 1.0, 0.6
    )
    use_impact_selection = st.sidebar.checkbox(
        "🎯 Smart Impact-Based Selection",
        value=True,
        help="Calculate potential AUC impact and suggest most impactful pairs",
    )
    candidate_pool_size = (
        st.sidebar.slider(
            "Candidate pool size",
            5,
            100,
            10,
            step=5,
            help="Number of pairs to evaluate for impact (larger = more thorough but slower)",
        )
        if use_impact_selection
        else 10
    )


    # ─── build candidate pool ───────────────────────────────────────────────────────
    meta = load_meta()  # <--  brings in Latitude / Longitude
    pairs = pairs_df.copy()
    # Remove already‑labelled
    pairs = pairs.merge(
        already.assign(reviewed=1), on=["src", "dst", "lag"], how="left", indicator=True
    )
    pairs = pairs[pairs["_merge"] == "left_only"].drop(
        columns=["_merge", "reviewed"], errors="ignore"
    )


    if pairs.empty:
        st.warning(
            "No more candidates meet the current filters. "
            "Try widening the freeway/direction filter or wait for the next model refresh."
        )
        st.stop()

    # Select pairs based on method chosen
    if use_impact_selection:
        st.title("🎯 Traffic Congestion Reviewer")

        # Use cached function to prevent re-calculation on every rerun
        with st.spinner("🔍 Analyzing candidates and calculating AUC impact..."):
            batch, error = get_impact_ranked_batch(
                pairs, candidate_pool_size, batch_size, lambda_w
            )

        if batch is not None and len(batch) > 0:
            st.markdown(
                f"_Showing **{len(batch)}** highest-impact pairs from {candidate_pool_size} candidates._"
            )
        elif error:
            st.error(f"❌ Error during impact calculation: {error}")
            st.info("🔄 Falling back to uncertainty-based selection...")
            use_impact_selection = False
            batch = None
        else:
            st.error(
                "❌ Impact calculation failed. Falling back to uncertainty-based selection."
            )
            use_impact_selection = False
            batch = None

    if not use_impact_selection or batch is None:
        # Traditional uncertainty-based selection (fallback)
        st.title("Causal‑pair reviewer")
        pairs["priority"] = lambda_w * pairs["uncert"] + (1 - lambda_w) * pairs["score"]
        batch = pairs.nlargest(batch_size, "priority").reset_index(drop=True)
        st.markdown(f"_Showing **{len(batch)}** most‑informative edges not yet reviewed._")

    # Safety check before proceeding
    if batch is None or len(batch) == 0:
        st.error("❌ No pairs available for review. Please check your data or settings.")
        st.stop()

    labels_to_append = []

    # ─── main loop ──────────────────────────────────────────────────────────────────
    for idx, row in batch.iterrows():
        src_display = format_station_info(row.src, meta, "cause")
        dst_display = format_station_info(row.dst, meta, "effect")

        st.subheader(f"{idx+1}. {src_display} → {dst_display}  (lag {row['lag'] * 5} min)")

        st.caption(
            f"pc = {row.pc:.3f} score = {row.score:.3f} uncert = {row.uncert:.2f}  "
            f"| lag = {row['lag']*5} min  | dist = {row['net_miles']:.1f} mi (~{row['net_miles'] / 20 * 60:.0f} min drive)"
        )
        # Create map with fallback for display issues
        try:
            src_latlon = meta.loc[row.src, ["Latitude", "Longitude"]].tolist()
            dst_latlon = meta.loc[row.dst, ["Latitude", "Longitude"]].tolist()

            # Ensure coordinates are clean floats
            src_lat, src_lon = float(src_latlon[0]), float(src_latlon[1])
            dst_lat, dst_lon = float(dst_latlon[0]), float(dst_latlon[1])

            # Create simple map centered between points
            center_lat = (src_lat + dst_lat) / 2
            center_lon = (src_lon + dst_lon) / 2

            # Create map with minimal configuration
            m = folium.Map(
                location=[center_lat, center_lon],
                zoom_start=10
            )

            # Add simple markers
            folium.Marker(
                [src_lat, src_lon],
                popup=f"Station {int(row.src)} (CAUSE)",
                icon=folium.Icon(color="green")
            ).add_to(m)

            folium.Marker(
                [dst_lat, dst_lon],
                popup=f"Station {int(row.dst)} (EFFECT)",
                icon=folium.Icon(color="red")
            ).add_to(m)

            # Add simple line
            folium.PolyLine(
                [[src_lat, src_lon], [dst_lat, dst_lon]],
                color="blue",
                weight=2
            ).add_to(m)

            # Display with minimal options
            st_folium(m, width=550, height=300, key=f"map_{idx}")

        except Exception as map_error:
            # Fallback to text display if map fails
            st.info("📍 **Station Locations:**")
            st.write(f"• **Source (Cause):** Station {int(row.src)} - {format_station_info(row.src, meta)}")
            st.write(f"• **Destination (Effect):** Station {int(row.dst)} - {format_station_info(row.dst, meta)}")
            st.write(f"• **Distance:** {row['net_miles']:.1f} miles (~{row['net_miles'] / 20 * 60:.0f} min drive)")

        choice = st.radio(
            "Is this causal?",
            ["Unreviewed", "Yes", "No", "Unsure"],
            horizontal=True,
            key=f"radio_{idx}",
        )

        if choice != "Unreviewed":
            labels_to_append.append(
                {
                    "src": int(row.src),
                    "dst": int(row.dst),
                    "lag": int(row.lag),
                    "label": 1 if choice == "Yes" else 0,
                }
            )

    st.write("---")

    if st.button("Submit reviewed labels", disabled=not labels_to_append):
        with st.spinner("Saving labels and retraining model..."):
            # 1. append feedback
            out = pd.DataFrame(labels_to_append)
            out.to_csv(
                NEW_LABELS,
                mode="a",
                header=not NEW_LABELS.exists(),
                index=False,
            )

            # 2. trigger immediate merge + retrain
            added, metrics = update_model.quick_update()

        # 3. show success message with improvement metrics
        success_msg = f"✅ Recorded {len(out)} labels ({added} new to seed). Model updated!"

        # Add AUC improvement if available
        if metrics.get("improvement") is not None:
            improvement = metrics["improvement"]
            improvement_pct = metrics.get("improvement_pct", 0)
            if improvement > 0:
                success_msg += (
                    f"\n🔥 AUC improved by +{improvement:.4f} (+{improvement_pct:.2f}%)!"
                )
            elif improvement < 0:
                success_msg += (
                    f"\n📉 AUC decreased by {improvement:.4f} ({improvement_pct:.2f}%)"
                )
            else:
                success_msg += (
                    f"\n➡️ AUC unchanged ({metrics.get('current_auc', 'N/A'):.4f})"
                )

        if metrics.get("current_auc") is not None:
            success_msg += f"\n📊 Current AUC: {metrics['current_auc']:.4f}"

        st.success(success_msg)

        # Small delay so user can see the success message
        import time

        time.sleep(1)

        # 4. clear cache and rerun to load fresh data
        st.cache_data.clear()
        st.rerun()


if __name__ == "__main__":
    main()