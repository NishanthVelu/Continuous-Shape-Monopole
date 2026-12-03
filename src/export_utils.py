from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def save_geometry_plot(record, path):
    mask=record["combined_mask"]
    fig,ax=plt.subplots(figsize=(14,4))
    ax.imshow(mask,origin="lower",extent=(0,80,0,20),interpolation="nearest",
              cmap="Blues",vmin=0,vmax=1,aspect="equal")
    ax.axvspan(0,2,facecolor="none",edgecolor="red",hatch="////")
    ax.axhspan(0,2,facecolor="none",edgecolor="red",hatch="////")
    ax.axvline(5,color="green",linestyle="--"); ax.axvline(55,color="green",linestyle="--")
    ax.set(xlim=(0,80),ylim=(0,20),xlabel="X (mm)",ylabel="Y (mm)")
    ax.set_xticks(range(0,81,5)); ax.set_yticks(range(0,21,2)); ax.grid(alpha=.2)
    ax.set_title(f"{record['geometry_id']} | span 50 mm | metal {record['metal_area_mm2']} mm² | utilization {record['footprint_utilization']*100:.1f}%")
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)

def export_dataset(records, output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"geometries.npz",
        extension_masks=np.stack([r["extension_mask"] for r in records]),
        stem_masks=np.stack([r["stem_mask"] for r in records]),
        combined_masks=np.stack([r["combined_mask"] for r in records]),
        geometry_ids=np.array([r["geometry_id"] for r in records]))
    pd.DataFrame([{
        "geometry_id":r["geometry_id"],"geometry_hash":r["geometry_hash"],
        "horizontal_span_mm":r["horizontal_span_mm"],
        "metal_area_mm2":r["metal_area_mm2"],"footprint_area_mm2":r["footprint_area_mm2"],
        "footprint_utilization_percent":round(r["footprint_utilization"]*100,3),
        "stem_length_mm":r["stem_length_mm"],"feed_x_cell":r["feed_x_cell"],"seed":r["seed"]
    } for r in records]).to_csv(out/"geometry_metadata.csv",index=False)
    (out/"generation_report.json").write_text(json.dumps({
        "count":len(records),"generator":"single_line_variable_breadth_v1",
        "horizontal_span_definition":"exact x-extent, not centreline path length",
        "config":records[0]["config"],"validated":True},indent=2))
    plots=out/"plots"; plots.mkdir(exist_ok=True)
    for i,r in enumerate(records[:20],1): save_geometry_plot(r,plots/f"{i:04d}_{r['geometry_id']}.png")
    return out
