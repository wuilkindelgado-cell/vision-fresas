"""Aplica el detector entrenado de maduración de fresas a fotos propias."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def argumentos() -> argparse.Namespace:
    raiz = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Detecta estados de madurez de fresas con YOLO.")
    parser.add_argument("--fuente", required=True, help="Una imagen, carpeta, video o cámara web (0).")
    parser.add_argument(
        "--modelo",
        default=str(raiz / "runs" / "madurez_fresas_v1" / "weights" / "best.pt"),
        help="Ruta de los pesos YOLO entrenados.",
    )
    parser.add_argument("--salida", default=str(raiz / "resultados" / "yolo"), help="Carpeta de resultados.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confianza mínima entre 0 y 1.")
    parser.add_argument("--imgsz", type=int, default=416, help="Tamaño de inferencia.")
    return parser.parse_args()


def main() -> int:
    args = argumentos()
    if not 0 <= args.conf <= 1:
        raise ValueError("--conf debe estar entre 0 y 1.")
    if not Path(args.modelo).is_file():
        raise FileNotFoundError(f"No se encontró el modelo: {args.modelo}")
    destino = Path(args.salida)
    modelo = YOLO(args.modelo)
    modelo.predict(
        source=args.fuente,
        conf=args.conf,
        imgsz=args.imgsz,
        device="cpu",
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(destino.parent.resolve()),
        name=destino.name,
        exist_ok=True,
    )
    print(f"Resultados anotados: {(destino.parent / destino.name).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
