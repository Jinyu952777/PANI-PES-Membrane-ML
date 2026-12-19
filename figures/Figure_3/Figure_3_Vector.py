#!/usr/bin/env python3
"""Replot manuscript Figure 3 from the archived Origin SHAP point coordinates.

SHAP_Points.csv and SHAP_Markers.csv are direct exports of the six point/marker
worksheets in the audited final Origin workbook. X, jittered Y, normalized Z,
feature order and summary marker values are preserved. Layout constants and
palette reproduce the manuscript artwork. Both figures are generated directly
with Matplotlib, with a vector color strip and native vector markers.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
W, H, DPI = 1951, 4400, 600
EXPORT_SIZE = (2928, 6600)
SCALE = EXPORT_SIZE[0]/W
PT = 72 / DPI * SCALE
# Main axis and feature tick labels at actual PDF size of 10 pt.
AXIS_LABEL_PT = 10.0
TICK_PX = 10/PT
MEAN_FILL = "#EEE9DF"
MEAN_EDGE = "#101F26"
MEDIAN_FILL = "#59666D"
MEDIAN_EDGE = "#40525B"

# Uniform color stops taken from the original a panel's color strip.
A_PALETTE = [
    (74,168,187), (76,169,187), (77,170,187), (79,172,187), (84,175,186),
    (87,177,186), (89,178,185), (93,181,184), (96,183,184), (98,185,183),
    (99,186,183), (100,187,183), (102,188,182), (104,189,182),
    (105,190,182), (107,191,181), (111,194,180), (118,190,180),
    (125,185,179), (129,183,179), (132,181,178), (138,176,177),
    (164,158,173), (168,156,173), (171,154,172), (173,153,172),
    (175,152,172), (178,149,171), (191,140,169), (195,138,169),
    (198,136,168), (204,131,167), (208,129,167), (211,126,166),
    (217,121,165),
]
# b/c use the darker blue endpoint and pink endpoint in the Origin artwork.
BC_PALETTE = [
    (37,141,193), (42,145,193), (47,148,192), (52,152,191), (56,155,190),
    (61,159,189), (65,162,189), (70,166,188), (74,168,187), (79,172,187),
    (84,175,186), (89,178,185), (93,181,184), (98,185,183), (102,188,182),
    (107,191,181), (111,194,180),
] + A_PALETTE[17:-1] + [(211,126,166)]
# Nonuniform Origin color levels reconstructed from isolated points in the
# archived artwork. Interpolate only the visual palette index; the underlying
# feature-value normalization Z and all plotted SHAP coordinates stay exact.
A_LEVELS = ((0, .12, .231, .28, .5, .561, .6, .748, 1),
            (0, 3, 6, 7, 16, 17, 20, 21, 34))
BC_LEVELS = ((0, .045, .085, .167, .222, .318, .458, .5, .6, .75, .766, .823, .937, 1),
             (0, 1, 2, 4, 4, 8, 14, 16, 18, 22, 23, 27, 31, 34))


@dataclass(frozen=True)
class Panel:
    task: str
    letter: str
    n_samples: int
    left: float
    top: float
    right: float
    bottom: float
    xmin: float
    xmax: float
    xticks: tuple[float, ...]
    decimals: int
    axis_title: str
    panel_position: tuple[float, float]
    legend_x: float
    legend_y: float
    legend_label_x: float
    names: tuple[str, ...]  # exact manuscript labels, descending importance


PANELS = (
    Panel("PWP", "a", 124, 550.5, 172.5, 1881.5, 1244.5, -.9, 1.6,
          (-.5, 0, .5, 1, 1.5), 1, r"SHAP value [log$_{10}$(PWP)]",
          (127, 131), 1626, 1141, 1697,
          ("Support", "Base polymer", "Post-doping", "Casting gap",
           "Polymerization T", "Conductive fraction", "NMP", "4MP",
           "Blended composite", "Total polymer", "APS", "Post-treatment time")),
    Panel("Rejection", "b", 159, 547.5, 1615.5, 1879.0, 2687.5, -49, 19,
          (-40, -30, -20, -10, 0, 10), 0, "SHAP value [percentage points]",
          (128,1556), 1635, 2580, 1705,
          ("Cond./polymer frac.", "Dope cond.frac.", "Solute MW", "Cond.amount",
           "NMP", "Polymerization T", "APS", "Support", "Coagulation", "DMF",
           "Feed conc.", "Dedoping")),
    Panel("Conductivity", "c", 44, 528.5, 3057.5, 1881.5, 4147, -2.2, 1.52,
          (-2,-1.5,-1,-.5,0,.5,1,1.5), 1, r"SHAP value [log$_{10}$(S m$^{-1}$)]",
          (135,3034), 1634, 4038, 1705,
          ("Dope wt%", "Inorganic acid", "Cond.loading", "Acid-doped", "Aromatic sulfonic",
           "Doped PANI", "Undoped", "Polymeric sulfonic", "Polymer content", "PPy-PMMA",
           "Cond./polymer", "PANI-EB")),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_data():
    all_points = read_csv(HERE / "SHAP_Points.csv")
    all_markers = read_csv(HERE / "SHAP_Markers.csv")
    require(len(all_points) == 3924 and len(all_markers) == 36, "Unexpected input size")
    for panel in PANELS:
        points = [r for r in all_points if r["Task"] == panel.task]
        marks = sorted([r for r in all_markers if r["Task"] == panel.task],
                       key=lambda r: int(r["Y_Tick_Position"]))
        require(len(points) == 12 * panel.n_samples and len(marks) == 12,
                f"Unexpected {panel.task} input size")
        for i, mark in enumerate(marks):
            feature = mark["Y_Tick_Label"]
            group = [r for r in points if r["Feature"] == feature]
            require(len(group) == len({r["Sample_Index"] for r in group}) == panel.n_samples,
                    f"Sample count differs: {panel.task} {feature}")
            x = np.array([float(r["X_SHAP"]) for r in group])
            y = np.array([float(r["Y_Plot"]) for r in group])
            norm = np.array([float(r["Z_Color_0_to_1"]) for r in group])
            jitter = np.array([float(r["Y_Jitter"]) for r in group])
            require(np.allclose(y, i+jitter, rtol=0, atol=1e-13) and
                    all(int(r["Y_Base"]) == i for r in group) and
                    np.isfinite(x).all() and np.isfinite(norm).all() and
                    np.all((0 <= norm) & (norm <= 1)), f"Invalid coordinates: {feature}")
            require(np.allclose([x.mean(), np.median(x), np.abs(x).mean()],
                                [float(mark["Mean_X"]), float(mark["Median_X"]),
                                 float(mark["Mean_Abs_SHAP"])], rtol=0, atol=1e-12),
                    f"Summary markers differ: {feature}")
        yield panel, points, marks


def tx(panel, x):
    return panel.left+(np.asarray(x)-panel.xmin)*(panel.right-panel.left)/(panel.xmax-panel.xmin)


def ty(panel, y):
    return panel.bottom-(np.asarray(y)+.7)*(panel.bottom-panel.top)/12.4


def label(ax, x, y, text, size_px=55.0, ha="left", va="baseline", **kwargs):
    return ax.text(x, y, text, fontsize=size_px*PT, ha=ha, va=va,
                   color="black", fontweight="normal", zorder=9, **kwargs)


def line(ax,x,y,width,color,zorder):
    return ax.plot(x,y,linewidth=width*PT,color=color,
                   solid_capstyle="butt",zorder=zorder)[0]


def mean_marker(ax,x,y,clip=None,zorder=5):
    item=ax.scatter(x,y,s=(24*PT)**2,marker="o",facecolors=MEAN_FILL,
                    edgecolors=MEAN_EDGE,linewidths=2.3*PT,zorder=zorder)
    if clip is not None:
        item.set_clip_path(clip)
    return item


def median_marker(ax,x,y,clip=None,zorder=6):
    item=ax.scatter(x,y,s=(30/np.sqrt(2)*PT)**2,marker="D",facecolors=MEDIAN_FILL,
                    edgecolors=MEDIAN_EDGE,linewidths=.9*PT,zorder=zorder)
    if clip is not None:
        item.set_clip_path(clip)
    return item


def draw_panel(ax,p,points,marks):
    clip=Rectangle((p.left,p.top),p.right-p.left,p.bottom-p.top,transform=ax.transData)
    palette=np.array(A_PALETTE if p.letter=="a" else BC_PALETTE,dtype=float)/255
    values=np.array([[float(r["X_SHAP"]),float(r["Y_Plot"]),float(r["Z_Color_0_to_1"])] for r in points])
    require(np.all((p.xmin<=values[:,0]) & (values[:,0]<=p.xmax)), f"Point outside x range: {p.task}")
    for i,name in enumerate(reversed(p.names)):
        y=float(ty(p,i))
        line(ax,[p.left,p.right],[y,y],2.15,"#C8C8C8",1)
        line(ax,[p.left-21,p.left],[y,y],4.5,"black",8)
        label(ax,p.left-36,y,name,TICK_PX,ha="right",va="center")
    levels=A_LEVELS if p.letter=="a" else BC_LEVELS
    indices=np.rint(np.interp(values[:,2], *levels)).astype(int)
    dot_colors=palette[indices]
    borders=dot_colors.copy()
    borders[:,:3]*=.91
    dots=ax.scatter(tx(p,values[:,0]),ty(p,values[:,1]),s=(13.8*PT)**2,
                    c=dot_colors,edgecolors=borders,linewidths=.85*PT,
                    marker="o",zorder=3)
    dots.set_clip_path(clip)
    means=np.array([float(r["Mean_X"]) for r in marks])
    medians=np.array([float(r["Median_X"]) for r in marks])
    y=ty(p,np.arange(12))
    mean_marker(ax,tx(p,means),y,clip)
    median_marker(ax,tx(p,medians),y,clip)
    zero=float(tx(p,0))
    line(ax,[zero]*2,[p.top,p.bottom],3.5,"#7D7D7D",7)
    ax.add_patch(Rectangle((p.left,p.top),p.right-p.left,p.bottom-p.top,
                           facecolor="none",edgecolor="black",linewidth=4.4*PT,zorder=8))
    for tick in p.xticks:
        x=float(tx(p,tick))
        line(ax,[x,x],[p.bottom,p.bottom+21],4.4,"black",8)
        label(ax,x,p.bottom+78,f"{tick:.{p.decimals}f}",TICK_PX,ha="center")
    label(ax,(p.left+p.right)/2,p.bottom+171,p.axis_title,AXIS_LABEL_PT/PT,ha="center")
    label(ax,*p.panel_position,p.letter,16/PT)
    mean_marker(ax,[p.legend_x],[p.legend_y],zorder=10)
    median_marker(ax,[p.legend_x],[p.legend_y+62],zorder=10)
    label(ax,p.legend_label_x,p.legend_y,"Mean",8/PT,va="center")
    label(ax,p.legend_label_x,p.legend_y+62,"Median",8/PT,va="center")
    require(len(dots.get_offsets())==12*p.n_samples, f"Unexpected plotted point count: {p.task}")


def draw_colorbar(ax):
    left,right,top,bottom=1039.,1743.,84.5,145.
    width=(right-left)/len(A_PALETTE)
    for i,rgb in enumerate(A_PALETTE):
        ax.add_patch(Rectangle((left+i*width,top),width,bottom-top,
                               facecolor=np.array(rgb)/255,
                               edgecolor="none",linewidth=0,zorder=3))
    ax.add_patch(Rectangle((left,top),right-left,bottom-top,facecolor="none",
                           edgecolor="black",linewidth=2.3*PT,zorder=8))
    label(ax,left-17,(top+bottom)/2,"Low",10/PT,ha="right",va="center")
    label(ax,right+15,(top+bottom)/2,"High",10/PT,va="center")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"reproduced")
    parser.add_argument("--arial",type=Path,default=Path("/System/Library/Fonts/Supplemental/Arial.ttf"))
    args=parser.parse_args()
    require(args.arial.is_file(),"Arial Regular not found")
    font_manager.fontManager.addfont(str(args.arial))
    family=font_manager.FontProperties(fname=str(args.arial)).get_name()
    mpl.rcParams.update({"font.family":family,"font.weight":"normal",
                        "mathtext.fontset":"custom","mathtext.rm":family,
                        "mathtext.it":family,"mathtext.bf":family,
                        "mathtext.default":"regular","axes.unicode_minus":False,
                        "pdf.fonttype":42,"savefig.bbox":None,"savefig.transparent":False})
    pdf,png=args.out/"Figure_3_Vector.pdf",args.out/"Figure_3_600dpi.png"
    require(not pdf.exists() and not png.exists(),"Choose a new output directory")
    fig=plt.figure(figsize=tuple(v/DPI for v in EXPORT_SIZE),dpi=DPI,facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    for panel,points,marks in load_data():
        draw_panel(ax,panel,points,marks)
    draw_colorbar(ax)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    require(fig.canvas.get_width_height()==EXPORT_SIZE,"Unexpected canvas size")
    labels=[(t.get_text(), t.get_window_extent(renderer)) for t in ax.texts]
    for index,(text,box) in enumerate(labels):
        require(0<=box.x0<box.x1<=EXPORT_SIZE[0] and 0<=box.y0<box.y1<=EXPORT_SIZE[1],f"Clipped label: {text}")
        for other, candidate in labels[index+1:]:
            require(not box.overlaps(candidate),f"Overlapping labels: {text} and {other}")
    args.out.mkdir(parents=True,exist_ok=True)
    with png.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=DPI,facecolor="white")
    with pdf.open("xb") as stream:
        fig.savefig(stream,format="pdf",dpi=DPI,facecolor="white",
                    metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    with Image.open(png) as image:
        image.load()
        require(image.format=="PNG" and image.size==EXPORT_SIZE
                and all(abs(d-DPI)<.01 for d in image.info["dpi"]), "Invalid PNG")
    reader=PdfReader(pdf)
    page=reader.pages[0]
    require(len(reader.pages)==1 and not page.images,"Raster image found or invalid PDF page count")
    require(tuple(round(float(v)*DPI/72) for v in (page.mediabox.width,page.mediabox.height))==EXPORT_SIZE,"Wrong PDF size")
    for resource in page["/Resources"]["/Font"].values():
        font=resource.get_object()
        require(font["/Subtype"]=="/Type0" and all("/FontFile2" in child.get_object()["/FontDescriptor"].get_object()
                 for child in font["/DescendantFonts"]),"PDF font not embedded")
    ops=Counter(op for _,op in ContentStream(page.get_contents(),reader).operations)
    require(ops[b"Tj"]+ops[b"TJ"]>0 and ops[b"Do"]==3924+72,"Unexpected vector/text objects")
    print(f"PASS: 3924 SHAP points, 36 means, 36 medians, no embedded raster images. {EXPORT_SIZE[0]} × {EXPORT_SIZE[1]} px at {DPI} dpi.")


if __name__=="__main__":
    main()
