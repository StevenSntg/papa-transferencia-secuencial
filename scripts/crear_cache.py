# -*- coding: utf-8 -*-
"""Genera la caché de imágenes 224 × 224 del cuaderno fuera de Colab (alternativa a la descarga en Colab).

Mendeley Data puede rechazar las descargas hechas desde las IP de Google Colab (así ocurrió el 07-12-2026). En ese
caso: (1) descargue los datos en local con `python scripts/descargar_datasets.py --destino ../datos`;
(2) ejecute, desde 02_CODIGO, `python scripts/crear_cache.py <carpeta de salida>`; (3) copie los cuatro archivos
(`campo_224.npy`, `campo_indice.csv`, `laboratorio_224.npy`, `laboratorio_indice.csv`) a
`MyDrive/TF_Grupo3_RN/cache/`. El cuaderno los reconoce («caché encontrada») y no vuelve a descargar nada.
Es una réplica exacta de `cargar_cache()` (sección 3 del cuaderno): mismo orden, misma interpolación bilineal.
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageOps
RAIZ = Path.cwd(); DATOS = RAIZ.parent / "datos"; CACHE = Path(sys.argv[1]); CACHE.mkdir(parents=True, exist_ok=True)
TAM = 224
CARPETA = {"campo": "campo_shabrina", "laboratorio": "plantvillage_papa"}
def leer_224(ruta):
    with Image.open(ruta) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im.resize((TAM, TAM), Image.BILINEAR), dtype=np.uint8)
for conjunto, csv in (("campo", "campo_particion.csv"), ("laboratorio", "laboratorio_particion.csv")):
    df = pd.read_csv(RAIZ / "particiones" / csv)
    rutas = [DATOS / CARPETA[conjunto] / c / a for c, a in zip(df["clase"], df["archivo"])]
    faltan = [r for r in rutas if not r.exists()]; assert not faltan, faltan[:3]
    t = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        X = np.stack(list(ex.map(leer_224, rutas)))
    np.save(CACHE / f"{conjunto}_{TAM}.npy", X)
    df[["clase", "archivo", "sha256"]].to_csv(CACHE / f"{conjunto}_indice.csv", index=False)
    print(conjunto, X.shape, f"{time.time()-t:.0f} s")
