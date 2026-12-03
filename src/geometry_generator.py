from __future__ import annotations
import argparse, csv, hashlib, itertools, json, time
from pathlib import Path
import numpy as np

GRID_WIDTH, GRID_HEIGHT = 80, 20
FEED_X, STEM_LENGTH = 30, 12
X_START, X_END = 5, 55                 # x=5..54; 50 mm projection
Y_MIN, Y_MAX = 9, 17
FOOTPRINT_AREA = 50 * 9
MIN_UTILIZATION = 0.60
MAX_BREADTH = 4
SEARCH_SPACE = (
    "Finite three-pass serpentine template: (30,12)->(5,12)->(5,14)->"
    "(54,14)->(54,17)->(5,17), with four independently varied breadth "
    "regions (1..4 cells). Unique final binary masks."
)

def build_fixed_stem():
    a = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=np.uint8)
    a[:STEM_LENGTH, FEED_X] = 1
    return a

def _paint_h(mask, x0, x1, y, breadth):
    start = -(breadth // 2)
    for x in range(min(x0,x1), max(x0,x1)+1):
        for k in range(breadth):
            yy = y + start + k
            if Y_MIN <= yy <= Y_MAX: mask[yy,x] = 1

def _paint_v(mask, x, y0, y1):
    for y in range(min(y0,y1), max(y0,y1)+1): mask[y,x] = 1

def _centreline():
    pts=[]
    waypoints=[(30,12),(5,12),(5,14),(54,14),(54,17),(5,17)]
    for (x0,y0),(x1,y1) in zip(waypoints,waypoints[1:]):
        dx=0 if x0==x1 else (1 if x1>x0 else -1)
        dy=0 if y0==y1 else (1 if y1>y0 else -1)
        x,y=x0,y0
        while True:
            p=(x,y)
            if not pts or pts[-1]!=p: pts.append(p)
            if (x,y)==(x1,y1): break
            x+=dx; y+=dy
    if len(pts)!=len(set(pts)): raise RuntimeError("Centreline self-intersects")
    return pts

def _mask(widths):
    m=np.zeros((GRID_HEIGHT,GRID_WIDTH),dtype=np.uint8)
    _paint_h(m,30,5,12,1)
    _paint_v(m,5,12,14)
    _paint_h(m,5,29,14,widths[0])
    _paint_h(m,30,54,14,widths[1])
    _paint_v(m,54,14,17)
    _paint_h(m,30,54,17,widths[3])
    _paint_h(m,5,29,17,widths[2])
    return m

def _components(mask):
    todo=set(map(tuple,np.argwhere(mask)))
    n=0
    while todo:
        n+=1; stack=[todo.pop()]
        while stack:
            y,x=stack.pop()
            for q in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if q in todo: todo.remove(q); stack.append(q)
    return n

def _validate(mask):
    errors=[]
    if mask.shape!=(20,80): errors.append("Wrong mask shape"); return False,errors,{}
    if np.any(mask & build_fixed_stem()): errors.append("Overlaps stem")
    if mask[:,:2].any(): errors.append("Left forbidden region occupied")
    if mask[:2,:].any(): errors.append("Bottom forbidden region occupied")
    cols=np.flatnonzero(mask.sum(axis=0))
    if len(cols)!=50 or cols[0]!=5 or cols[-1]!=54: errors.append("Horizontal projection is not exactly 50 mm")
    if mask[12,30]!=1: errors.append("Feed cell (30,12) missing")
    if mask[:,5:30].sum()==0 or mask[:,31:55].sum()==0: errors.append("Both feed sides are not used")
    if _components(mask)!=1: errors.append("Extension is disconnected")
    area=int(mask[9:18,5:55].sum()); util=area/450
    if util<MIN_UTILIZATION: errors.append("Utilization below 60%")
    metrics={"horizontal_span_mm":50,"metal_area_mm2":area,"footprint_area_mm2":450,
             "footprint_utilization":util,"footprint_utilization_percent":100*util,
             "connected_components":_components(mask)}
    return not errors,errors,metrics

def _record(mask,widths,index):
    stem=build_fixed_stem(); digest=hashlib.sha256(mask.tobytes()).hexdigest()
    area=int(mask[9:18,5:55].sum()); util=area/450
    return {"geometry_id":"CSM_EXH_"+digest[:12],"geometry_index":index,
      "geometry_hash":digest,"extension_mask":mask.copy(),"stem_mask":stem,
      "combined_mask":np.maximum(mask,stem),"centreline":_centreline(),
      "breadths":list(widths),"breadth_regions":dict(zip(
        ("lane1_left","lane1_right","lane2_left","lane2_right"),widths)),
      "horizontal_span_mm":50,"horizontal_x_start_mm":5,"horizontal_x_end_mm":55,
      "stem_length_mm":12,"feed_x_cell":30,"metal_area_mm2":area,
      "footprint_area_mm2":450,"footprint_utilization":util,
      "footprint_utilization_percent":100*util,"connected_components":1,
      "config":{"grid_width_mm":80,"grid_height_mm":20,"cell_size_mm":1,
        "feed_x_cell":30,"stem_length_mm":12,"horizontal_span_mm":50,
        "minimum_footprint_utilization":0.60,"search_space":SEARCH_SPACE}}

def iter_all_geometries():
    seen=set(); idx=0
    for widths in itertools.product(range(1,5),repeat=4):
        m=_mask(widths); ok,_,_=_validate(m)
        if not ok: continue
        h=hashlib.sha256(m.tobytes()).hexdigest()
        if h in seen: continue
        seen.add(h); idx+=1
        yield _record(m,widths,idx)

def validate_geometry(record,cfg=None):
    ok,errors,metrics=_validate(np.asarray(record["extension_mask"],dtype=np.uint8))
    if not ok: raise ValueError("Geometry validation failed: "+"; ".join(errors))
    return {"valid":True,**metrics}

def generate_geometry(cfg=None,seed=None,max_attempts=5000):
    try: return next(iter_all_geometries())
    except StopIteration: raise RuntimeError("No valid geometry in the defined search family")

def generate_many(count,seed=20261202,cfg=None):
    if count<1: raise ValueError("count must be at least 1")
    out=[]
    for r in iter_all_geometries():
        out.append(r)
        if len(out)>=count: return out
    raise RuntimeError(f"Only {len(out)} valid unique geometries exist; requested {count}")

def _save_plot(record,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(14,4))
    ax.imshow(record["combined_mask"],origin="lower",extent=(0,80,0,20),
      interpolation="nearest",cmap="Blues",vmin=0,vmax=1,aspect="equal")
    ax.axvspan(0,2,facecolor="none",edgecolor="red",hatch="////")
    ax.axhspan(0,2,facecolor="none",edgecolor="red",hatch="////")
    ax.axvline(5,color="green",linestyle="--"); ax.axvline(55,color="green",linestyle="--")
    ax.set(xlim=(0,80),ylim=(0,20),xlabel="X (mm)",ylabel="Y (mm)")
    ax.set_xticks(range(0,81,5)); ax.set_yticks(range(0,21,1)); ax.grid(alpha=.2)
    ax.set_title(f'{record["geometry_id"]} | metal={record["metal_area_mm2"]} mm² | utilization={record["footprint_utilization_percent"]:.1f}%')
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def generate_exhaustive(output_dir="data/exhaustive_geometries",save_plots=True):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    plotdir=out/"plots"
    if save_plots: plotdir.mkdir(exist_ok=True)
    masks=[]; ids=[]; rows=[]; start=time.time()
    for r in iter_all_geometries():
        validate_geometry(r)
        masks.append(r["combined_mask"]); ids.append(r["geometry_id"])
        rows.append({"geometry_index":r["geometry_index"],"geometry_id":r["geometry_id"],
          "geometry_hash":r["geometry_hash"],"horizontal_span_mm":50,
          "metal_area_mm2":r["metal_area_mm2"],"footprint_area_mm2":450,
          "footprint_utilization_percent":round(r["footprint_utilization_percent"],4),
          "stem_length_mm":12,"feed_x_cell":30,**r["breadth_regions"]})
        if save_plots: _save_plot(r,plotdir/(r["geometry_id"]+".png"))
    if not masks: raise RuntimeError("No valid geometries found in defined search family")
    np.savez_compressed(out/"geometries.npz",
      combined_masks=np.stack(masks).astype(np.uint8),geometry_ids=np.asarray(ids))
    with (out/"geometry_metadata.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report={"status":"completed","generator":"csm_exhaustive_serpentine_v1",
      "search_space":SEARCH_SPACE,"enumeration_complete":True,
      "unique_valid_geometry_count":len(masks),"elapsed_seconds":round(time.time()-start,3),
      "duplicate_final_masks_removed":True,
      "scope_warning":"Exhaustive only for the explicitly defined three-pass template and four breadth regions; not every conceivable grid path.",
      "outputs":["geometries.npz","geometry_metadata.csv","generation_report.json","plots/"]}
    (out/"generation_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="data/exhaustive_geometries")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    print(json.dumps(generate_exhaustive(a.output,not a.no_plots),indent=2))

if __name__=="__main__": main()
