"""Convierte Strawberry-DS (Parquet de Hugging Face) a formato YOLO.

El archivo de origen conserva las etiquetas expertas de seis estados. Este
script no inventa etiquetas: solo cambia el orden de sus clases al usado por
este proyecto y crea train/val/test sin mezclar las particiones publicadas.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


# Orden del dataset: Early-Turning, Green, Late-Turning, Red, Turning, White.
# Orden del proyecto: Green, White, Early-Turning, Turning, Late-Turning, Red.
MAPA_CLASES = {1: 0, 5: 1, 0: 2, 4: 3, 2: 4, 3: 5}
NOMBRES = ["verde", "blanco", "cambio_temprano", "cambio", "cambio_tardio", "rojo_maduro"]
MAPA_SPLIT = {"train": "train", "valid": "val", "test": "test"}


def argumentos() -> argparse.Namespace:
    raiz = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Convierte Strawberry-DS a formato YOLO.")
    parser.add_argument("--origen", type=Path, default=raiz / "data" / "fuente" / "strawberry_ds.parquet")
    parser.add_argument("--destino", type=Path, default=raiz / "data" / "yolo")
    return parser.parse_args()


def preparar_carpetas(destino: Path) -> None:
    """Recrea solo el dataset generado, nunca toca el Parquet original."""
    if destino.exists():
        shutil.rmtree(destino)
    for particion in ("train", "val", "test"):
        (destino / "images" / particion).mkdir(parents=True)
        (destino / "labels" / particion).mkdir(parents=True)


def etiqueta_yolo(categoria: int, caja: list[float], ancho: int, alto: int) -> str | None:
    """Convierte una caja XYWH en píxeles a una fila normalizada de YOLO."""
    if categoria not in MAPA_CLASES or len(caja) != 4:
        return None
    x, y, w, h = caja
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(ancho), x + w), min(float(alto), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    centro_x = (x1 + x2) / 2 / ancho
    centro_y = (y1 + y2) / 2 / alto
    ancho_yolo = (x2 - x1) / ancho
    alto_yolo = (y2 - y1) / alto
    return f"{MAPA_CLASES[categoria]} {centro_x:.6f} {centro_y:.6f} {ancho_yolo:.6f} {alto_yolo:.6f}"


def main() -> int:
    args = argumentos()
    if not args.origen.is_file():
        raise FileNotFoundError(f"No existe el archivo fuente: {args.origen}")
    preparar_carpetas(args.destino)
    tabla = pq.read_table(args.origen)
    conteo = Counter()
    descartadas = 0

    for indice, fila in enumerate(tabla.to_pylist()):
        particion = MAPA_SPLIT.get(fila["split"])
        if particion is None:
            raise ValueError(f"Partición desconocida en la fila {indice}: {fila['split']!r}")
        datos = fila["image"]["bytes"]
        imagen = cv2.imdecode(np.frombuffer(datos, dtype=np.uint8), cv2.IMREAD_COLOR)
        if imagen is None:
            raise ValueError(f"No se pudo decodificar la imagen de la fila {indice}.")
        alto, ancho = imagen.shape[:2]
        nombre = f"fresa_{indice:04d}.jpg"
        ruta_imagen = args.destino / "images" / particion / nombre
        ruta_etiqueta = args.destino / "labels" / particion / f"fresa_{indice:04d}.txt"
        ok, codificada = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise OSError(f"No se pudo codificar la fila {indice}.")
        codificada.tofile(str(ruta_imagen))

        lineas = []
        for categoria, caja in zip(fila["objects"]["categories"], fila["objects"]["bbox"]):
            linea = etiqueta_yolo(categoria, caja, ancho, alto)
            if linea is None:
                descartadas += 1
                continue
            lineas.append(linea)
            conteo[(particion, NOMBRES[MAPA_CLASES[categoria]])] += 1
        ruta_etiqueta.write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")

    yaml = args.destino / "data.yaml"
    ruta_absoluta = args.destino.resolve().as_posix()
    yaml.write_text(
        f"path: {ruta_absoluta}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {nombre}\n" for i, nombre in enumerate(NOMBRES)),
        encoding="utf-8",
    )
    print(f"Dataset YOLO creado en: {args.destino.resolve()}")
    for particion in ("train", "val", "test"):
        total = sum(conteo[(particion, nombre)] for nombre in NOMBRES)
        print(f"{particion}: {total} cajas; " + ", ".join(f"{nombre}={conteo[(particion, nombre)]}" for nombre in NOMBRES))
    print(f"Cajas descartadas por estar fuera de imagen o ser inválidas: {descartadas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
