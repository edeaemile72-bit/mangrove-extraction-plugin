# -*- coding: utf-8 -*-
"""
Repartition conception/confirmation des 85 zones de confusion
(sample_data/fp_digitizing_guide.gpkg) pour la methodologie de
construction de MTDI.

Correctif par rapport au document de methodologie : la stratification
"par polygone d'origine" ne s'applique pas ici -- les 85 zones sont des
clusters de faux positifs, pas des polygones de verite terrain (2/85
seulement touchent un polygone digitalise). Regle appliquee a la place :

1. Si un champ identifiant un rattachement des zones a l'une des 3
   grappes spatiales du projet existe dans le fichier, le tirage est
   stratifie par grappe (une grappe entiere ne peut pas se retrouver
   scindee entre conception et confirmation).
2. Sinon, tirage aleatoire simple des 85 zones individuelles (deja des
   entites geographiques distinctes, pas de regroupement a respecter).

A la date d'ecriture de ce script, fp_digitizing_guide.gpkg (couche
fp_high_confidence_clusters) ne contient que les champs cluster_id (id
propre a chaque zone, pas un identifiant de grappe), n_pixels,
ndvi_mean, proba_mean -- aucun champ de grappe -- donc la regle 2
s'applique. La detection reste automatique (voir GRAPPE_FIELD_CANDIDATES)
pour rester correcte si le fichier est un jour enrichi d'un tel champ.

RANDOM_STATE = 42, coherent avec RANDOM_STATE (mangrove_extraction/core/
band_discovery.py) et random_state=42 (EDEA_SegClassify/core/
classification.py).
"""
import os

import numpy as np
from pyogrio.raw import read as read_vector
from pyogrio.raw import write as write_vector

REPO_ROOT = r"C:\Users\HP\mangrove_extraction_plugin"
INPUT_PATH = os.path.join(REPO_ROOT, "sample_data", "fp_digitizing_guide.gpkg")
OUTPUT_CONCEPTION = os.path.join(REPO_ROOT, "sample_data", "mtdi_zones_conception.gpkg")
OUTPUT_CONFIRMATION = os.path.join(REPO_ROOT, "sample_data", "mtdi_zones_confirmation.gpkg")

RANDOM_STATE = 42
CONCEPTION_FRACTION = 0.70

# Noms de champ recherches pour detecter un rattachement a l'une des 3
# grappes spatiales du projet (~2.214E/6.347N, ~2.175E/6.338N,
# ~2.204E/6.343N) -- distinct de cluster_id, qui identifie la zone
# elle-meme (1 zone = 1 cluster de faux positifs), pas un regroupement
# de zones.
GRAPPE_FIELD_CANDIDATES = [
    "grappe", "grappe_id", "groupe", "groupe_id",
    "cluster_group", "spatial_cluster", "macro_cluster",
]


def find_grappe_field(fields):
    fields_lower = {f.lower(): f for f in fields}
    for candidate in GRAPPE_FIELD_CANDIDATES:
        if candidate in fields_lower:
            return fields_lower[candidate]
    return None


def main():
    print(f"Lecture de '{INPUT_PATH}'...")
    meta, _index, geometry_wkb, field_data = read_vector(INPUT_PATH)
    fields = list(meta['fields'])
    n = len(geometry_wkb)
    print(f"  {n} zones, champs : {fields}")

    rng = np.random.RandomState(RANDOM_STATE)
    conception_mask = np.zeros(n, dtype=bool)

    grappe_field = find_grappe_field(fields)
    if grappe_field is not None:
        print(f"\nChamp de grappe detecte : '{grappe_field}' -- tirage stratifie par grappe.")
        grappe_values = field_data[fields.index(grappe_field)]
        print("Repartition par grappe :")
        for g in sorted(set(grappe_values.tolist())):
            members = np.where(grappe_values == g)[0]
            rng.shuffle(members)
            n_g_conception = round(CONCEPTION_FRACTION * len(members))
            conception_mask[members[:n_g_conception]] = True
            print(f"  grappe {g!r} : {len(members)} zones -> "
                  f"{n_g_conception} conception / {len(members) - n_g_conception} confirmation")
    else:
        print(f"\nAucun champ de grappe trouve parmi {fields} -- "
              f"tirage aleatoire simple des {n} zones, sans stratification.")
        order = rng.permutation(n)
        n_conception = round(CONCEPTION_FRACTION * n)
        conception_mask[order[:n_conception]] = True

    conception_sel = np.where(conception_mask)[0]
    confirmation_sel = np.where(~conception_mask)[0]

    print(f"\nGraine aleatoire (random_state) : {RANDOM_STATE}")
    print(f"Total zones : {n}")
    print(f"Conception : {len(conception_sel)} zones")
    print(f"Confirmation : {len(confirmation_sel)} zones")

    def _write_subset(path, selection):
        geom_subset = geometry_wkb[selection]
        field_data_subset = [col[selection] for col in field_data]
        write_vector(
            path, geom_subset, field_data_subset, fields,
            geometry_type=meta['geometry_type'], crs=meta['crs'],
            driver='GPKG', encoding=meta.get('encoding'),
        )

    _write_subset(OUTPUT_CONCEPTION, conception_sel)
    _write_subset(OUTPUT_CONFIRMATION, confirmation_sel)
    print(f"\nEcrit : {OUTPUT_CONCEPTION} ({len(conception_sel)} zones)")
    print(f"Ecrit : {OUTPUT_CONFIRMATION} ({len(confirmation_sel)} zones)")


if __name__ == "__main__":
    main()
