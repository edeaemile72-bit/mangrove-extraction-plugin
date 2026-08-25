# -*- coding: utf-8 -*-
"""
Genere les figures scientifiques de l'article (matplotlib, PNG 600 dpi) :

  fig1_boxplots_indices_by_class.png   : NDVI/NDWI/MNDWI par classe (pixel)
  fig2_feature_importance_dilution.png : importances RF, Config A vs B (MTDI)
  fig3_threshold_tradeoff.png          : rappel/precision/Kappa-zone vs seuil
  fig4_mtdi_top_candidates.png         : Top candidats MTDI Phase 1 (importance RF)
  fig5_ground_truth_map.png            : carte des polygones de verite terrain
                                          sur composite couleur reelle Sentinel-2
  fig6_qc_illustration.png             : NDVI/NDWI des 2 polygones re-etiquetes
                                          vs exemples genuins (controle qualite)

Les donnees des figures 2, 3, 4 et 6 sont deja connues (resultats deja
obtenus et rapportes cette session / dans METHODOLOGY.md) -- reprises
telles quelles, pas recalculees. Les figures 1 et 5 necessitent une
extraction de donnees supplementaire (valeurs de pixels par classe,
composite RGB), faite ici.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib_scalebar.scalebar import ScaleBar

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
sys.path.insert(0, REPO_ROOT + r"\scripts")
sys.path.insert(0, REPO_ROOT)

import test_mtdi_features_rf as base  # noqa: E402
from mangrove_extraction.core import indices  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, "experiments", "mtdi_exploration", "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})

CLASS_COLORS = {"Mangrove": "#2E7D32", "Cocoteraie": "#F9A825",
                "Fourré littoral à tendance marécageuse": "#5C6BC0"}
CLASS_LABELS = {"Mangrove": "Mangrove", "Cocoteraie": "Coconut plantation",
                 "Fourré littoral à tendance marécageuse": "Brackish thicket"}


def rasterize_class_mask(class_name, transform, shape):
    from pyogrio.raw import read as read_vector
    from rasterio.features import rasterize
    from shapely import wkb
    from shapely.geometry import mapping

    meta, _index, geometry_wkb, field_data = read_vector(base.GROUND_TRUTH_PATH)
    fields = list(meta["fields"])
    labels = field_data[fields.index("descriptio")]
    keep = np.where(labels == class_name)[0]
    geoms = [mapping(wkb.loads(geometry_wkb[i])) for i in keep]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    shapes = [(g, 1) for g in geoms]
    mask = rasterize(shapes=shapes, out_shape=shape, transform=transform, fill=0,
                      dtype="uint8", all_touched=False)
    return mask.astype(bool)


def fig1_boxplots(bands, height, width, transform):
    print("Figure 1 : boxplots NDVI/NDWI/MNDWI par classe...")
    ndvi = indices.ndvi(bands[3], bands[2])
    ndwi = indices.ndwi(bands[1], bands[3])
    mndwi = indices.mndwi(bands[1], bands[4]) if bands.shape[0] > 4 else None

    class_names = ["Mangrove", "Cocoteraie", "Fourré littoral à tendance marécageuse"]
    masks = {c: rasterize_class_mask(c, transform, (height, width)) for c in class_names}

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, (index_name, raster) in zip(axes, [("NDVI", ndvi), ("NDWI", ndwi), ("MNDWI", mndwi)]):
        data = [raster[masks[c]] for c in class_names]
        bp = ax.boxplot(data, tick_labels=[CLASS_LABELS[c] for c in class_names],
                         patch_artist=True, showfliers=False, widths=0.55)
        for patch, c in zip(bp["boxes"], class_names):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.75)
        for median in bp["medians"]:
            median.set_color("black")
        ax.set_title(index_name, fontweight="bold")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Index value" if index_name == "NDVI" else "")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Per-pixel index distributions by class (corrected ground truth)", y=1.02,
                  fontweight="bold")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig1_boxplots_indices_by_class.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


def fig2_importance_dilution():
    print("Figure 2 : dilution des importances RF (Config A vs B)...")
    features = ["B02", "B03", "B04", "B08", "NDVI", "NDWI", "MNDWI", "B11"]
    config_a = [0.1082, 0.1092, 0.1383, 0.1143, 0.1512, 0.1405, 0.1100, 0.1284]
    config_b = [0.0942, 0.0890, 0.1267, 0.0850, 0.1023, 0.0994, 0.1048, 0.1209]
    extra = ["RATIO_B04_B08", "RATIO_B02_B04"]
    extra_importance = [0.0956, 0.0821]

    labels = features + extra
    a_vals = config_a + [0, 0]
    b_vals = config_b + extra_importance

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar(x - width / 2, a_vals, width, label="Config A (8 features, production)",
           color="#1565C0", alpha=0.85)
    ax.bar(x + width / 2, b_vals, width, label="Config B (+2 MTDI candidates, 10 features)",
           color="#EF6C00", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Random Forest feature importance")
    ax.set_title("Feature importance dilution when adding redundant candidates",
                  fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig2_feature_importance_dilution.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


def fig3_threshold_tradeoff():
    print("Figure 3 : compromis rappel/precision/Kappa-zone selon le seuil...")
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                  0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    recall = [0.879, 0.812, 0.731, 0.643, 0.572, 0.485, 0.404, 0.334, 0.262, 0.202,
              0.138, 0.090, 0.054, 0.029, 0.017, 0.005, 0.003, 0.002, 0.001]
    precision = [0.243, 0.294, 0.325, 0.352, 0.374, 0.405, 0.424, 0.431, 0.444, 0.476,
                 0.500, 0.516, 0.522, 0.485, 0.543, 0.400, 0.500, 1.000, 1.000]
    kappa_zone = [0.0118, 0.0706, 0.0941, 0.1059, 0.1882, 0.2471, 0.3059, 0.3882, 0.4706,
                  0.5647, 0.7059, 0.7882, 0.8706, 0.8941, 0.9647, 0.9765, 0.9882, 1.0000, 1.0000]

    fig, ax1 = plt.subplots(figsize=(8.5, 5))
    l1, = ax1.plot(thresholds, recall, "o-", color="#2E7D32", label="Mangrove recall (full scene)")
    l2, = ax1.plot(thresholds, precision, "s-", color="#C62828", label="Mangrove precision (full scene)")
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Recall / Precision")
    ax1.axvline(0.20, color="gray", linestyle="--", alpha=0.6)
    ax1.text(0.205, 0.05, "production\ndefault (0.20)", fontsize=8.5, color="gray")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    l3, = ax2.plot(thresholds, kappa_zone, "^-", color="#5C6BC0", alpha=0.8,
                    label="Mean zone kappa (85 false-positive zones)")
    ax2.set_ylabel("Mean zone kappa", color="#5C6BC0")
    ax2.tick_params(axis="y", labelcolor="#5C6BC0")

    lines = [l1, l2, l3]
    ax1.legend(lines, [line.get_label() for line in lines], frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=9)
    ax1.set_title("Precision/recall trade-off vs. zone-level kappa across decision thresholds",
                  fontweight="bold")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig3_threshold_tradeoff.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


def fig4_mtdi_top_candidates():
    print("Figure 4 : top candidats MTDI Phase 1 (importance RF)...")
    import pandas as pd
    csv_path = os.path.join(REPO_ROOT, "experiments", "mtdi_exploration", "outputs",
                             "mtdi_phase1_candidates.csv")
    df = pd.read_csv(csv_path).sort_values("importance_RF_multivariee", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#EF6C00" if n in ("RATIO_B04_B08", "RATIO_B02_B04") else "#1565C0"
              for n in df["nom_candidat"]]
    ax.barh(df["nom_candidat"][::-1], df["importance_RF_multivariee"][::-1],
            color=colors[::-1], alpha=0.85)
    ax.set_xlabel("Random Forest importance (polygon-level, Phase 1 screen)")
    ax.set_title("Top 15 of 39 MTDI candidates by multivariate importance\n"
                  "(orange = the 2 candidates later tested in the pixel pipeline)",
                  fontweight="bold", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig4_mtdi_top_candidates.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


def fig5_ground_truth_map(bands, height, width, transform):
    print("Figure 5 : carte de la verite terrain sur composite couleur reelle...")
    import rasterio
    from pyogrio.raw import read as read_vector
    from shapely import wkb

    def stretch(band, p_lo=2, p_hi=98):
        lo, hi = np.percentile(band, [p_lo, p_hi])
        return np.clip((band - lo) / (hi - lo + 1e-6), 0, 1)

    rgb = np.dstack([stretch(bands[2]), stretch(bands[1]), stretch(bands[0])])  # R,G,B = B04,B03,B02

    meta, _index, geometry_wkb, field_data = read_vector(base.GROUND_TRUTH_PATH)
    fields = list(meta["fields"])
    labels = field_data[fields.index("descriptio")]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(rgb, extent=(transform.c, transform.c + width * transform.a,
                           transform.f + height * transform.e, transform.f))

    class_colors_map = {**CLASS_COLORS}
    plotted_classes = set()
    for wkb_bytes, label in zip(geometry_wkb, labels):
        if label not in class_colors_map:
            continue
        geom = wkb.loads(wkb_bytes)
        color = class_colors_map[label]
        geoms_iter = geom.geoms if hasattr(geom, "geoms") else [geom]
        for g in geoms_iter:
            xs, ys = g.exterior.xy
            ax.plot(xs, ys, color=color, linewidth=1.1)
        plotted_classes.add(label)

    handles = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_LABELS[c])
               for c in CLASS_COLORS if c in plotted_classes]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=9)
    ax.set_title("Study area: true-colour Sentinel-2 composite with ground-truth polygons\n"
                  "(tile T31NDH, Bénin coast, 2026-05-27)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Easting (m, EPSG:32631)")
    ax.set_ylabel("Northing (m, EPSG:32631)")

    # Barre d'echelle (coin inferieur gauche, sur la lagune -- fond sombre, aucun
    # polygone ni la legende, qui est en haut a droite, ne s'y trouvent). dx=1 car
    # les axes sont deja en metres (EPSG:32631 projete).
    scalebar = ScaleBar(
        dx=1, units="m", dimension="si-length", location="lower left",
        box_alpha=0.75, box_color="white", color="black",
        font_properties={"size": 9}, scale_loc="top", pad=0.6, border_pad=0.6,
    )
    ax.add_artist(scalebar)

    # Fleche du nord (coin inferieur droit, sur l'ocean/la plage -- zone degagee,
    # sans polygone, distincte de la legende (haut droite) et de la barre
    # d'echelle (bas gauche)). Repere axes (0..1) : reste au meme endroit relatif
    # quelle que soit l'emprise de la carte. Grille projetee UTM (EPSG:32631),
    # donc "vers le haut" = plein nord exactement. Contour blanc (path_effects)
    # pour rester lisible quel que soit le fond (eau sombre ou sable clair).
    import matplotlib.patheffects as pe

    arrow = ax.annotate(
        "N", xy=(0.94, 0.17), xytext=(0.94, 0.05), xycoords="axes fraction",
        textcoords="axes fraction", ha="center", va="center", fontsize=13,
        fontweight="bold", color="black",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=2.2, mutation_scale=22,
                         path_effects=[pe.withStroke(linewidth=3, foreground="white")]),
    )
    arrow.set_path_effects([pe.withStroke(linewidth=3, foreground="white")])

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig5_ground_truth_map.png")
    fig.savefig(out, bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"  saved: {out} (600 dpi)")


def fig6_qc_illustration():
    print("Figure 6 : controle qualite -- polygones re-etiquetes vs exemples genuins...")
    from matplotlib.patches import Patch

    categories = [
        "Relabelled #1\n(8.54 ha, was\n\"Brackish thicket\")",
        "Relabelled #2\n(6.45 ha, was\n\"Brackish thicket\")",
        "Genuine brackish\nthicket (unchanged,\nn=9 px)",
        "Genuine water\n(unchanged, n=84 px)",
    ]
    ndvi_values = [0.039, 0.007, 0.183, -0.006]
    ndwi_values = [-0.030, -0.016, -0.153, 0.003]

    colors_ndvi = ["#cb4335", "#cb4335", "#388e3c", "#1f618d"]
    colors_ndwi = ["#ec9ec0", "#ec9ec0", "#a2c4a4", "#aed6f1"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(categories))
    width = 0.35

    ax.bar(x - width / 2, ndvi_values, width, color=colors_ndvi, label="NDVI", edgecolor="none")
    ax.bar(x + width / 2, ndwi_values, width, color=colors_ndwi, hatch="//",
           edgecolor="black", linewidth=0.6, label="NDWI")
    ax.axhline(0, color="black", linewidth=0.8, zorder=3)

    ax.set_title("Ground-truth quality control: spectral signature of the two largest\n"
                  "relabelled polygons vs. genuine examples of each class",
                  fontsize=11, fontweight="bold", pad=12)
    ax.set_ylabel("Index value (per-polygon pixel mean)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", linestyle="-", alpha=0.2, color="gray")
    ax.set_axisbelow(True)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    legend_elements = [
        Patch(facecolor="gray", edgecolor="none", label="NDVI"),
        Patch(facecolor="lightgray", hatch="//", edgecolor="black", linewidth=0.6, label="NDWI"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", frameon=False, fontsize=11)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_qc_illustration.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out}")


def main():
    print("Construction des bandes (pour figures 1 et 5)...")
    bands, swir_b11, gt_mask, polygon_ids, zone_ids, height, width = base.build_inputs()
    import rasterio
    with rasterio.open(base.R10_BAND_PATHS["B02"]) as ref:
        transform = ref.transform

    bands_with_b11 = np.concatenate([bands, swir_b11[np.newaxis, ...]], axis=0)

    fig1_boxplots(bands_with_b11, height, width, transform)
    fig2_importance_dilution()
    fig3_threshold_tradeoff()
    fig4_mtdi_top_candidates()
    fig5_ground_truth_map(bands, height, width, transform)
    fig6_qc_illustration()

    print("\nToutes les figures generees dans:", OUT_DIR)


if __name__ == "__main__":
    main()
