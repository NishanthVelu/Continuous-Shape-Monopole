from pathlib import Path
import streamlit as st
import pandas as pd
from config.geometry_config import GeometryConfig
from src.geometry_generator import generate_geometry,generate_many,validate_geometry
from src.export_utils import save_geometry_plot,export_dataset

st.set_page_config(page_title="CSM Single-Line Geometry",layout="wide")
st.title("Continuous Shape Monopole — Single-Line Geometry Generator")
st.caption("80×20 mm | 1 mm cells | fixed 12 mm stem at x=30 | exact 50 mm horizontal span")
cfg=GeometryConfig(); cfg.validate()
with st.sidebar:
    seed=st.number_input("Random seed",0,2**32-1,20261202)
    count=st.number_input("Dataset size",1,5000,10)
    st.markdown("**Fixed constraints**")
    st.write("Variable breadth: 1–4 cells")
    st.write("Footprint: 50 × 9 mm")
    st.write("Centreline: meandering U-shaped route")
    st.write("Feed x=30; stem=12 mm; horizontal span=50 mm; footprint utilization 60–75%.")
a,b=st.tabs(["Preview one","Generate dataset"])
with a:
    if st.button("Generate preview",type="primary"):
        try:
            r=generate_geometry(cfg,int(seed)); m=validate_geometry(r,cfg)
            st.session_state["preview"]=r; st.session_state["metrics"]=m
        except Exception as e: st.error(str(e))
    if "preview" in st.session_state:
        r=st.session_state["preview"]; m=st.session_state["metrics"]
        p=Path("preview_geometry.png"); save_geometry_plot(r,p)
        st.image(str(p),use_container_width=True)
        c1,c2,c3=st.columns(3)
        c1.metric("Horizontal span",f"{m['horizontal_span_mm']} mm")
        c2.metric("Metal area",f"{m['metal_area_mm2']} mm²")
        c3.metric("Footprint utilization",f"{m['footprint_utilization_percent']:.1f}%")
        st.success("Passed independent geometry validation.")
with b:
    if st.button("Generate and export dataset",type="primary"):
        try:
            records=generate_many(int(count),int(seed),cfg)
            out=export_dataset(records,Path("data")/f"single_line_seed_{int(seed)}")
            st.session_state["records"]=records; st.success(f"Exported {len(records)} geometries to {out}")
        except Exception as e: st.error(str(e))
    if "records" in st.session_state:
        st.dataframe(pd.DataFrame([{"ID":r["geometry_id"],"Span (mm)":r["horizontal_span_mm"],
            "Metal area (mm²)":r["metal_area_mm2"],"Utilization (%)":round(r["footprint_utilization"]*100,2)}
            for r in st.session_state["records"]]),use_container_width=True)
