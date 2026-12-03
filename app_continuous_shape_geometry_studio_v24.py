from __future__ import annotations

import io
import json
import sys
import hashlib
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry.grid import create_base_geometry
from diverse_geometry_generator_full_domain_v24 import (
    FAMILIES,
    ATTACHMENT_MODES,
    GENERATOR_VERSION,
    OPERATING_FREQUENCY_MHZ,
    LAMBDA12_MM,
    AREA_DENOMINATOR_MM2,
    MAX_COMPLETE_HORIZONTAL_SPAN_MM,
    FIXED_FEED_X_MM,
    LOCAL_UTILIZATION_MIN,
    LOCAL_UTILIZATION_MAX,
    CenteredFeedGeometryConfig,
    make_geometry,
    generate_unique_geometries,
)

# ---------------------------------------------------------------------------
# Page and project descriptions
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Continuous Shape Monopole | Geometry Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FAMILY_INFO = {
    "wide_meander": {
        "title": "Wide Meander",
        "tagline": "A thick serpentine conductor with repeated broad turns.",
        "description": "A 2–4-cell-wide conductor follows a repeated serpentine route. Broad turns and open windows make the geometry visually distinct while preserving one continuous metal region.",
        "visual_cues": "Wide trace · repeated U-turns · open windows",
    },
    "double_meander": {
        "title": "Double Meander",
        "tagline": "Two adjacent serpentine channels joined into one conductor.",
        "description": "Two multi-cell-wide meander paths are joined at selected locations. The resulting metal region has parallel channels and deliberate openings.",
        "visual_cues": "Parallel channels · connecting bridges · open slots",
    },
    "branched_patch": {
        "title": "Branched Patch",
        "tagline": "A wide backbone with connected transverse metal arms.",
        "description": "A broad horizontal backbone supports thick transverse branches and short terminal arms. All arms are physically connected to the main conductor.",
        "visual_cues": "Wide backbone · T-branches · variable width",
    },
    "rectangular_loop_array": {
        "title": "Rectangular Loop Array",
        "tagline": "A series of connected rectangular metal loops.",
        "description": "Multiple rectangular loop regions are joined along a shared horizontal backbone. The loops remain open internally and form one continuous conductor.",
        "visual_cues": "Rectangular loops · shared backbone · apertures",
    },
    "slotted_serpentine": {
        "title": "Slotted Serpentine",
        "tagline": "A broad serpentine ribbon with deliberate internal slots.",
        "description": "A thick folded conductor creates elongated open slots. Short bridges keep the metal region connected without filling the openings.",
        "visual_cues": "Wide ribbon · internal slots · folded path",
    },
    "step_meander": {
        "title": "Step Meander",
        "tagline": "A stepped path with variable-width turns and plateaus.",
        "description": "The conductor alternates between elevated and lowered sections, using broad metal sections rather than a one-cell line.",
        "visual_cues": "Stepped profile · broad turns · variable width",
    },
    "loop_meander_hybrid": {
        "title": "Loop–Meander Hybrid",
        "tagline": "Rectangular loop sections integrated into a meandering backbone.",
        "description": "Several open rectangular loops are integrated into one continuous meandering conductor, with a small number of short external arms.",
        "visual_cues": "Open loops · meander backbone · short arms",
    },
    "interlaced_meander": {
        "title": "Interlaced Meander",
        "tagline": "Two folded paths connected by transverse bridges.",
        "description": "Upper and lower folded paths are linked at selected positions to create a connected multi-channel metal region with visible openings.",
        "visual_cues": "Upper/lower channels · bridges · interlaced path",
    },
    "multi_loop_branched": {
        "title": "Multi-Loop Branched",
        "tagline": "Multiple loop sections with selected transverse branches.",
        "description": "A connected backbone carries several open rectangular loops and short branches. The geometry balances looped current paths with a compact footprint.",
        "visual_cues": "Multiple loops · side branches · connected backbone",
    },
}
ATTACHMENT_INFO = {
    "left_only": {
        "title": "Left Only",
        "description": (
            "The extension conductor connects to the left-side approved "
            "junction of the fixed vertical stem. The rest of the geometry "
            "may extend through the left, central and right portions of the "
            "permitted domain."
        ),
    },
    "both_sides": {
        "title": "Both Sides",
        "description": (
            "The extension conductor connects at both approved stem-side "
            "junctions. Both contacts must belong to one 4-neighbour connected "
            "conductor; the two contacts must not be represented as separate "
            "components."
        ),
    },
    "right_only": {
        "title": "Right Only",
        "description": (
            "The extension conductor connects to the right-side approved "
            "junction of the fixed vertical stem. The geometry should still "
            "make meaningful use of the available domain on both sides where "
            "the connection and topology permit it."
        ),
    },
}

FAMILY_ORDER = list(FAMILIES)
ATTACHMENT_ORDER = ["left_only", "both_sides", "right_only"]


def _new_config():
    return CenteredFeedGeometryConfig()


def _spatial_occupancy(mask: np.ndarray) -> dict[str, float]:
    """Extension-mask occupancy in left, centre and right domain zones."""
    # Exclude fixed stem. These zones partition x=2..79.
    zones = {
        "Left zone (2–26 mm)": (2, 27),
        "Centre zone (27–53 mm)": (27, 54),
        "Right zone (54–80 mm)": (54, 80),
    }
    result = {}
    for label, (x0, x1) in zones.items():
        region = mask[:, x0:x1].astype(bool)
        result[label] = float(region.sum() / region.size) if region.size else 0.0
    return result


def _geometry_description(record: dict[str, Any]) -> str:
    family = FAMILY_INFO[record["family"]]
    attachment = ATTACHMENT_INFO[record["attachment_mode"]]
    zones = _spatial_occupancy(record["extension_mask"])
    used = [name.split(" ")[0].lower() for name, value in zones.items() if value >= 0.10]
    spatial = ", ".join(used) if used else "limited portions of the domain"
    return (
        f'{family["tagline"]} Attachment: {attachment["title"]}. '
        f'The extension occupies {record["generated_area_mm2"]:,} mm² '
        f'({record["area_utilization"]:.1%} of local free space), with metal '
        f'distributed across: {spatial}.'
    )


def _render_geometry(ax, record, forbidden_mask):
    """Render individual 1 mm cells, forbidden zones, stem and dimensions."""
    from matplotlib.patches import Rectangle
    extension = np.asarray(record["extension_mask"], dtype=bool)
    full = np.asarray(record["full_mask"], dtype=bool)
    fixed = full & ~extension
    forbidden = np.asarray(forbidden_mask, dtype=bool)

    for yy, xx in np.argwhere(forbidden):
        ax.add_patch(Rectangle(
            (xx, yy), 1, 1, facecolor="#ffe3e3", edgecolor="#d62728",
            hatch="///", linewidth=0.45, zorder=1,
        ))
    for yy, xx in np.argwhere(extension):
        ax.add_patch(Rectangle(
            (xx, yy), 1, 1, facecolor="#171717", edgecolor="#555555",
            linewidth=0.32, zorder=3,
        ))
    for yy, xx in np.argwhere(fixed):
        ax.add_patch(Rectangle(
            (xx, yy), 1, 1, facecolor="#1769d2", edgecolor="#0b3d82",
            linewidth=0.38, zorder=4,
        ))

    x0 = float(record.get("design_window_x0_mm", 5))
    x1 = float(record.get("design_window_x1_mm", x0 + 50))
    ax.axvline(x0, color="#159447", linestyle="--", linewidth=1.25, zorder=5)
    ax.axvline(x1, color="#159447", linestyle="--", linewidth=1.25, zorder=5)
    ax.text((x0+x1)/2, 20.35, "50 mm design window", ha="center", va="bottom",
            fontsize=8, color="#087a36", weight="bold", clip_on=False)

    ax.set_xlim(0, 80)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(0, 81, 5))
    ax.set_yticks(np.arange(0, 21, 2))
    ax.set_xticks(np.arange(0, 81, 1), minor=True)
    ax.set_yticks(np.arange(0, 21, 1), minor=True)
    ax.grid(which="minor", color="#9ca3af", alpha=0.30, linewidth=0.35)
    ax.grid(which="major", color="#6b7280", alpha=0.35, linewidth=0.55)
    ax.set_xlabel("X position (mm)", fontsize=9)
    ax.set_ylabel("Y position (mm)", fontsize=9)
    ax.tick_params(labelsize=8)


def _find_candidate(family, attachment, starting_seed, config, attempts=80):
    last_error = None
    for offset in range(attempts):
        seed = int(starting_seed + offset)
        try:
            return make_geometry(family, attachment, seed=seed, config=config)
        except ValueError as exc:
            last_error = str(exc)
    raise RuntimeError(
        f"No valid candidate found for {family}/{attachment} after "
        f"{attempts} seeds. Last validation message: {last_error}"
    )


def _make_gallery(config, seed):
    records = {}
    errors = {}
    for family_index, family in enumerate(FAMILY_ORDER):
        for attach_index, attachment in enumerate(ATTACHMENT_ORDER):
            start_seed = seed + family_index * 1009 + attach_index * 137
            try:
                records[(family, attachment)] = _find_candidate(
                    family, attachment, start_seed, config
                )
            except Exception as exc:
                errors[(family, attachment)] = str(exc)
    return records, errors


def _record_metrics(record):
    return {
        "Family": FAMILY_INFO[record["family"]]["title"],
        "Attachment": ATTACHMENT_INFO[record["attachment_mode"]]["title"],
        "Extension area (mm²)": record["generated_area_mm2"],
        "Local-window utilization (%)": round(record["area_utilization"] * 100, 2),
        "Local free-space denominator (mm²)": record["area_denominator_mm2"],
        "Horizontal span (mm)": record["complete_horizontal_span_mm"],
        "Left reach from stem (mm)": record["left_reach_from_stem_mm"],
        "Right reach from stem (mm)": record["right_reach_from_stem_mm"],
        "Vertical span (mm)": record["vertical_span_mm"],
        "Connected components": record["components"],
        "Stem contacts": record["stem_contact_count"],
        "λ/12 exceeded": record["lambda12_span_exceeded"],
        "Geometry hash": record["geometry_hash"],
    }


def _record_metadata(record):
    return {
        key: value
        for key, value in record.items()
        if key not in {"extension_mask", "full_mask", "morphology_mask", "morphology_window_mask"}
    }


def _plot_png(record, forbidden_mask):
    fig, ax = plt.subplots(figsize=(12, 3.5), dpi=180)
    _render_geometry(ax, record, forbidden_mask)
    ax.set_title(
        f'{FAMILY_INFO[record["family"]]["title"]} | '
        f'{ATTACHMENT_INFO[record["attachment_mode"]]["title"]}',
        fontsize=12, weight="bold",
    )
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def _build_all_geometries_pdf(records, forbidden_mask):
    """Create one multi-page PDF: one clearly labelled geometry per page."""
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        total = len(records)
        for index, record in enumerate(records, start=1):
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.suptitle(
                f'Geometry {index:04d} of {total:04d} — '
                f'{FAMILY_INFO[record["family"]]["title"]} | '
                f'{ATTACHMENT_INFO[record["attachment_mode"]]["title"]}',
                fontsize=16, fontweight="bold", y=0.96,
            )
            ax = fig.add_axes([0.08, 0.30, 0.84, 0.54])
            _render_geometry(ax, record, forbidden_mask)
            metrics = [
                f'Generated extension area: {record["generated_area_mm2"]} mm²',
                f'Local-window utilization: {record["area_utilization"] * 100:.1f}% ({record["generated_area_mm2"]}/{record["area_denominator_mm2"]} mm²)',
                f'Complete horizontal span: {record["complete_horizontal_span_mm"]} mm / 50 mm',
                f'Local design window: x={record["design_window_x0_mm"]}–{record["design_window_x1_mm"]} mm',
                f'Left reach / right reach: {record["left_reach_from_stem_mm"]} / '
                f'{record["right_reach_from_stem_mm"]} mm',
                f'Vertical span: {record["vertical_span_mm"]} mm',
                f'Attachment mode: {ATTACHMENT_INFO[record["attachment_mode"]]["title"]}',
                f'Morphology: {FAMILY_INFO[record["family"]]["title"]}',
                f'Connected components: {record["components"]} | '
                f'Stem contacts: {record["stem_contact_count"]}',
                f'Geometry hash: {record["geometry_hash"]}',
            ]
            fig.text(
                0.10, 0.23, "\\n".join(metrics),
                ha="left", va="top", fontsize=10, linespacing=1.5,
            )
            fig.text(
                0.10, 0.06,
                "80 × 20 mm grid | visible 1 × 1 mm cells | fixed stem at x=30 mm | "
                "local free-space utilization 60–76% | λ/12 reported, not enforced",
                fontsize=8, color="#444444",
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

config = _new_config()
base = create_base_geometry(config)
forbidden_mask = base["forbidden_mask"]

st.title("Continuous Shape Monopole — Geometry Studio")
st.caption(
    "Centered-feed geometry design · 50 mm total-span constraint · multi-cell morphology comparison"
)

with st.sidebar:
    st.header("Design domain")
    st.markdown(
        """
        **80 × 20 mm** design grid  
        **1 × 1 mm** square cells  
        Fixed vertical stem at x = 30 mm  
        **2 mm** forbidden strip at left and bottom
        """
    )
    st.divider()
    st.header("Generation constraints")
    st.metric("Fixed stem position", f"x = {FIXED_FEED_X_MM:.0f} mm")
    st.metric("Maximum complete H-span", f"≤ {MAX_COMPLETE_HORIZONTAL_SPAN_MM:.0f} mm")
    st.metric("Local utilization target", "60–76%")
    st.metric("Area denominator", "Free cells in 50 mm window")
    st.metric("Utilization policy", "Enforced")
    st.caption("Forbidden cells and fixed stem cells inside the selected 50 mm window are excluded from the denominator.")
    st.metric("Reference frequency", f"{OPERATING_FREQUENCY_MHZ:.0f} MHz")
    st.metric("Reference λ/12", f"{LAMBDA12_MM:.2f} mm")
    st.warning(
        "λ/12 is reported, not enforced. Local-window extension utilization is enforced at 60–76%."
    )
    st.caption(
        "Fixed stem: x=30 mm. The complete conductor horizontal span, including "
        "the stem, is limited to 50 mm total and may be distributed across both "
        "sides. The 50 mm window shifts within the available left/right domain. "
        "The fixed stem and forbidden cells are excluded from the local free-space denominator. The generated extension must occupy 60–76% of that 50 mm window."
    )
    st.divider()
    st.header("Gallery controls")
    gallery_seed = st.number_input(
        "Gallery seed", min_value=0, max_value=2**31 - 1,
        value=2026, step=1,
    )
    refresh_gallery = st.button("Refresh 9 × 3 gallery", use_container_width=True)
    st.divider()
    st.header("Dataset generation")
    minimum_count = st.number_input(
        "Minimum unique geometries to aim for", min_value=1500, max_value=10000,
        value=1500, step=100,
    )
    max_attempts = st.number_input(
        "Autonomous candidate-search budget", min_value=100_000,
        max_value=5_000_000, value=1_000_000, step=100_000,
    )
    st.caption(
        "V24 uses a system-random seed and freely explores all 9 morphology families "
        "and all 3 attachment modes without fixed quotas or a round-robin pattern. "
        "The minimum is a success floor, not an exact 2,000-record target: search "
        "continues until the minimum is reached or the attempt budget is exhausted. "
        "Near-duplicate checks compare the sparse pre-expansion morphology, so the "
        "60–76% area-filling step does not make unrelated shapes look artificially similar."
    )
    start_generation = st.button(
        "Generate all geometries",
        type="primary",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# 9 morphology families × 3 attachment modes
# ---------------------------------------------------------------------------

if "v24_gallery_seed" not in st.session_state:
    st.session_state["v24_gallery_seed"] = int(gallery_seed)
if "v24_gallery" not in st.session_state or refresh_gallery:
    st.session_state["v24_gallery_seed"] = int(gallery_seed)
    with st.spinner("Constructing and validating the 27 gallery geometries..."):
        gallery, gallery_errors = _make_gallery(
            config, st.session_state["v24_gallery_seed"]
        )
    st.session_state["v24_gallery"] = gallery
    st.session_state["v24_gallery_errors"] = gallery_errors

gallery = st.session_state.get("v24_gallery", {})
gallery_errors = st.session_state.get("v24_gallery_errors", {})

st.header("Generated multi-cell geometry gallery")
st.markdown(
    """
    Each row represents one of nine multi-cell morphology families. Each column represents the
    connection mode to the fixed stem at x=30 mm. Each shape has a seed-selected horizontal window; its complete conductor span is at most 50 mm. Black cells are metal;
    hatched grey regions are forbidden. Every plot uses the same 80 × 20 mm
    coordinate system so the shapes can be compared directly.
    """
)

# Header row
header_cols = st.columns([0.78, 1, 1, 1])
with header_cols[1]:
    st.markdown("### Left Only")
with header_cols[2]:
    st.markdown("### Both Sides")
with header_cols[3]:
    st.markdown("### Right Only")

for family in FAMILY_ORDER:
    row_cols = st.columns([0.78, 1, 1, 1], gap="small")
    with row_cols[0]:
        st.markdown(f"#### {FAMILY_INFO[family]['title']}")
        st.caption(FAMILY_INFO[family]["visual_cues"])
    for col, attachment in zip(row_cols[1:], ATTACHMENT_ORDER):
        with col:
            record = gallery.get((family, attachment))
            if record is None:
                st.error("No valid candidate")
                st.caption(gallery_errors.get((family, attachment), "Not generated"))
                continue

            fig, ax = plt.subplots(figsize=(7.0, 2.8), dpi=170)
            _render_geometry(ax, record, forbidden_mask)
            ax.set_title(
                f'{FAMILY_INFO[family]["title"]} · '
                f'{ATTACHMENT_INFO[attachment]["title"]}',
                fontsize=9, weight="bold",
            )
            fig.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown(
                f'**Area:** {record["generated_area_mm2"]:,} mm²  \n'
                f'**Local-window utilization:** {record["area_utilization"]:.1%}  \n'
                f'**Local free space:** {record["area_denominator_mm2"]:,} mm²  \n'
                f'**H-span:** {record["complete_horizontal_span_mm"]:.0f} / 50 mm  \n'
                f'**Left reach:** {record["left_reach_from_stem_mm"]:.0f} mm · '
f'**Right reach:** {record["right_reach_from_stem_mm"]:.0f} mm  \n'
                f'**V-span:** {record["vertical_span_mm"]} mm'
            )
            with st.expander("Geometry description and validation"):
                st.write(_geometry_description(record))
                st.write(ATTACHMENT_INFO[attachment]["description"])
                st.write(
                    f'Connected components: **{record["components"]}** · '
                    f'Stem contacts: **{record["stem_contact_count"]}**'
                )
                st.write(
                    f'λ/12 exceeded: **{"Yes" if record["lambda12_span_exceeded"] else "No"}**'
                )
                st.code(record["geometry_hash"][:24], language="text")
                st.download_button(
                    "Download this geometry PNG",
                    data=_plot_png(record, forbidden_mask),
                    file_name=f'{family}_{attachment}_geometry.png',
                    mime="image/png",
                    key=f"png_{family}_{attachment}",
                    use_container_width=True,
                )

st.divider()

# ---------------------------------------------------------------------------
# Image descriptions / morphology reference
# ---------------------------------------------------------------------------

st.header("Morphology descriptions")
for start in range(0, len(FAMILY_ORDER), 3):
    desc_cols = st.columns(3)
    for col, family in zip(desc_cols, FAMILY_ORDER[start:start + 3]):
        with col:
            st.subheader(FAMILY_INFO[family]["title"])
            st.write(FAMILY_INFO[family]["description"])
            st.caption(FAMILY_INFO[family]["visual_cues"])

st.header("Attachment descriptions")
attach_cols = st.columns(3)
for col, attachment in zip(attach_cols, ATTACHMENT_ORDER):
    with col:
        st.subheader(ATTACHMENT_INFO[attachment]["title"])
        st.write(ATTACHMENT_INFO[attachment]["description"])

with st.expander("Design-domain legend and measurement definitions"):
    st.markdown(
        """
        - **Black cells:** generated horizontal extension metal.
        - **Blue cells:** fixed vertical antenna stem.
        - **Red hatched cells:** forbidden region; generated metal is prohibited there.
        - **Green dashed lines:** selected 50 mm horizontal design window.
        - **Extension area:** number of occupied extension cells × 1 mm².
        - **Local-window utilization:** extension area divided by free cells inside the selected 50 mm window; accepted range is 60–76%.
        - **Full-grid conductor occupancy:** extension plus fixed stem ÷ 1,600 mm²; must not exceed 70%.
        - **Horizontal span:** full conductor x-extent, including the fixed stem.
        - **Vertical span:** full conductor y-extent, including the fixed stem.
        - **Connectivity:** one component under 4-neighbour adjacency; diagonal
          touching alone does not count as electrical connection.
        - **λ/12 status:** comparison against 41.64 mm at 600 MHz. In this
          Shape-priority version it is diagnostic only, not a rejection filter.
        """
    )

# ---------------------------------------------------------------------------
# Gallery summary and selected geometry detail
# ---------------------------------------------------------------------------

st.header("Gallery comparison table")
gallery_rows = [
    _record_metrics(gallery[(f, a)])
    for f in FAMILY_ORDER
    for a in ATTACHMENT_ORDER
    if (f, a) in gallery
]
if gallery_rows:
    gallery_df = pd.DataFrame(gallery_rows)
    st.dataframe(gallery_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download gallery metrics CSV",
        data=gallery_df.to_csv(index=False).encode("utf-8"),
        file_name="v24_gallery_metrics.csv",
        mime="text/csv",
    )

st.header("Detailed geometry inspector")
available_keys = [
    (f, a) for f in FAMILY_ORDER for a in ATTACHMENT_ORDER
    if (f, a) in gallery
]
if available_keys:
    labels = {
        f'{FAMILY_INFO[f]["title"]} — {ATTACHMENT_INFO[a]["title"]}': (f, a)
        for f, a in available_keys
    }
    selected_label = st.selectbox("Select geometry", list(labels.keys()))
    selected_key = labels[selected_label]
    selected_record = gallery[selected_key]
    detail_left, detail_right = st.columns([2, 1])
    with detail_left:
        fig, ax = plt.subplots(figsize=(12, 4), dpi=150)
        _render_geometry(ax, selected_record, forbidden_mask)
        ax.set_title(selected_label, fontsize=12, weight="bold")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with detail_right:
        st.metric("Extension metal area", f'{selected_record["generated_area_mm2"]:,} mm²')
        st.metric("Local-window utilization", f'{selected_record["area_utilization"]:.1%}')
        st.metric("Local free-space denominator", f'{selected_record["area_denominator_mm2"]:,} mm²')
        st.metric("Full-grid conductor occupancy", f'{selected_record["total_grid_utilization"]:.1%} / 70% max')
        st.metric("Complete horizontal span", f'{selected_record["complete_horizontal_span_mm"]} mm')
        st.metric("Vertical span", f'{selected_record["vertical_span_mm"]} mm')
        st.metric("Connected components", selected_record["components"])
        st.metric("Stem contacts", selected_record["stem_contact_count"])
        st.write(_geometry_description(selected_record))
        selected_npz = io.BytesIO()
        np.savez_compressed(
            selected_npz,
            extension_mask=selected_record["extension_mask"].astype(np.uint8),
            full_mask=selected_record["full_mask"].astype(np.uint8),
            metadata_json=np.asarray(json.dumps(_record_metadata(selected_record))),
        )
        st.download_button(
            "Download selected geometry NPZ",
            data=selected_npz.getvalue(),
            file_name=(
                f'{selected_record["family"]}_'
                f'{selected_record["attachment_mode"]}.npz'
            ),
            mime="application/octet-stream",
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

st.divider()
st.header("Unique dataset generation")
st.write(
    "Generate a bounded set of geometries across the selected families and "
    "attachment modes. Exact duplicate masks are rejected. Each accepted "
    "geometry retains its mask, morphology label, attachment mode, metrics "
    "and validation metadata."
)

if start_generation:
    with st.spinner(
        "V24 is autonomously exploring morphology and attachment combinations, "
        "validating each candidate, and filtering structural near-duplicates. This may take time..."
    ):
        generation_result = generate_unique_geometries(
            minimum_count=int(minimum_count),
            seed=None,
            attachment_modes=tuple(ATTACHMENT_ORDER),
            families=tuple(FAMILY_ORDER),
            max_attempts=int(max_attempts),
            config=config,
            max_morphology_similarity=0.88,
        )
    st.session_state["v24_generation_result"] = generation_result
    st.session_state["v24_zip_bytes"] = None

if "v24_generation_result" in st.session_state:
    result = st.session_state["v24_generation_result"]
    records = result["records"]
    st.subheader("Generation status")
    if result["status"] == "MINIMUM_REACHED":
        st.success(
            f'Minimum reached: {result["generated_count"]:,} unique geometries retained '
            f'(minimum {result["minimum_requested_count"]:,}). Search used '
            f'{result["attempts"]:,} candidate attempts.'
        )
    else:
        st.warning(
            f'Search budget exhausted: {result["generated_count"]:,} unique geometries '
            f'retained against the minimum of {result["minimum_requested_count"]:,}. '
            'Review the rejection breakdown before deciding whether to run another independent search.'
        )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Unique geometries", result["generated_count"])
    metric_cols[1].metric("Candidate attempts", result["attempts"])
    metric_cols[2].metric("Rejected candidates", result["failed_candidates"])
    metric_cols[3].metric("Near-duplicate rejections", result["near_duplicate_count"])
    st.caption(
        f"System-random search seed: {result['random_seed_used']} · "
        f"Exact duplicate rejections: {result['exact_duplicate_count']:,} · "
        f"Invalid candidates: {result['failed_candidates']:,} · "
        f"Morphology similarity limit: {result['maximum_allowed_morphology_jaccard_similarity']:.0%}"
    )
    distribution_cols = st.columns(2)
    with distribution_cols[0]:
        st.markdown("**Family exploration counts**")
        st.dataframe(pd.DataFrame([
            {"Morphology family": key, "Accepted": value}
            for key, value in result["family_counts"].items()
        ]), use_container_width=True, hide_index=True)
    with distribution_cols[1]:
        st.markdown("**Attachment exploration counts**")
        st.dataframe(pd.DataFrame([
            {"Attachment mode": key, "Accepted": value}
            for key, value in result["attachment_counts"].items()
        ]), use_container_width=True, hide_index=True)

    if records:
        data_rows = [_record_metrics(record) for record in records]
        dataset_df = pd.DataFrame(data_rows)
        st.dataframe(dataset_df, use_container_width=True, hide_index=True)

        masks = np.stack([r["extension_mask"] for r in records]).astype(np.uint8)
        full_masks = np.stack([r["full_mask"] for r in records]).astype(np.uint8)
        morphology_masks = np.stack([r["morphology_mask"] for r in records]).astype(np.uint8)
        metadata = [_record_metadata(r) for r in records]

        npz_buffer = io.BytesIO()
        np.savez_compressed(
            npz_buffer,
            extension_masks=masks,
            full_masks=full_masks,
            morphology_masks=morphology_masks,
            metadata_json=np.asarray(json.dumps(metadata)),
            generator_version=np.asarray(GENERATOR_VERSION),
            operating_frequency_mhz=np.asarray(OPERATING_FREQUENCY_MHZ),
            lambda12_mm=np.asarray(LAMBDA12_MM),
            lambda12_enforced=np.asarray(False),
            area_denominator_mm2=np.asarray([r["area_denominator_mm2"] for r in records]),
            fixed_feed_x_mm=np.asarray(FIXED_FEED_X_MM),
            max_complete_horizontal_span_mm=np.asarray(MAX_COMPLETE_HORIZONTAL_SPAN_MM),
        )
        report = {k: v for k, v in result.items() if k != "records"}
        report.update({
            "area_utilization_policy": "enforced_local_window_60_to_76_percent",
            "local_utilization_range": [LOCAL_UTILIZATION_MIN, LOCAL_UTILIZATION_MAX],
            "max_complete_horizontal_span_mm": MAX_COMPLETE_HORIZONTAL_SPAN_MM,
            "lambda12_enforced": False,
            "design_domain_mm": [80, 20],
            "fixed_feed_x_mm": FIXED_FEED_X_MM,
            "families_included": list(FAMILY_ORDER),
            "attachment_modes_included": list(ATTACHMENT_ORDER),
            "download_contains": [
                "all generated geometry PNGs",
                "final extension, full conductor and pre-expansion morphology masks in NPZ",
                "metrics CSV",
                "per-geometry metadata JSON",
                "generation report JSON",
            ],
        })

        if st.session_state.get("v24_pdf_bytes") is None:
            progress = st.progress(0, text="Preparing the combined geometry PDF...")
            # Build one page per generated geometry; keep the full gallery in one file.
            pdf_bytes = _build_all_geometries_pdf(records, forbidden_mask)
            progress.progress(1.0, text=f"PDF ready: {len(records):,} geometries")
            progress.empty()
            st.session_state["v24_pdf_bytes"] = pdf_bytes

        st.success(
            f"Single PDF ready with {len(records):,} generated geometries "
            f"across {len(records):,} pages."
        )
        st.download_button(
            "Download ALL generated geometries (single PDF)",
            data=st.session_state["v24_pdf_bytes"],
            file_name="continuous_shape_monopole_v24_all_geometries.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

        # Keep separate quick downloads for users who only need numerical data.
        quick_cols = st.columns(2)
        with quick_cols[0]:
            st.download_button(
                "Download masks only (NPZ)",
                data=npz_buffer.getvalue(),
                file_name="continuous_shape_monopole_v24_dataset.npz",
                mime="application/octet-stream",
                use_container_width=True,
            )
        with quick_cols[1]:
            st.download_button(
                "Download metrics (CSV)",
                data=dataset_df.to_csv(index=False).encode("utf-8"),
                file_name="continuous_shape_monopole_v24_metrics.csv",
                mime="text/csv",
                use_container_width=True,
            )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.divider()
st.caption(
    f"Generator V{GENERATOR_VERSION} · {OPERATING_FREQUENCY_MHZ:.0f} MHz reference · "
    f"λ/12 = {LAMBDA12_MM:.2f} mm (reported only) · "
    "Geometry generation is not an EM/MoM performance validation."
)
