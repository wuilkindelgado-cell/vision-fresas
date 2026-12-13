"""Entrena un detector YOLO de las seis etapas de madurez de la fresa."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def argumentos() -> argparse.Namespace:
    raiz = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Entrena YOLO con Strawberry-DS.")
    parser.add_argument("--modelo", default=str(raiz.parent / "yolo11n.pt"), help="Pesos base .pt.")
    parser.add_argument("--data", default=str(raiz / "data" / "yolo" / "data.yaml"), help="data.yaml de YOLO.")
    parser.add_argument("--epocas", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--lote", type=int, default=4)
    parser.add_argument("--dispositivo", default="cpu", help="cpu, 0, 0,1, etc.")
    parser.add_argument("--nombre", default="madurez_fresas_v1")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para el orden y aumentos del entrenamiento.")
    return parser.parse_args()


def main() -> int:
    args = argumentos()
    if not Path(args.data).is_file():
        raise FileNotFoundError(f"No existe {args.data}. Ejecute primero preparar_strawberry_ds.py.")
    if not Path(args.modelo).is_file():
        raise FileNotFoundError(f"No existe el modelo base: {args.modelo}")
    modelo = YOLO(args.modelo)
    modelo.train(
        data=args.data,
        epochs=args.epocas,
        imgsz=args.imgsz,
        batch=args.lote,
        device=args.dispositivo,
        project=str(Path(__file__).resolve().parents[1] / "runs"),
        name=args.nombre,
        exist_ok=True,
        pretrained=True,
        patience=10,
        workers=0,
        seed=args.semilla,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
