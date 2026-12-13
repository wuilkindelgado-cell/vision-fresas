# Vision Fresas

Detección del estado de maduración de fresas con YOLO11n y OpenCV. Reconoce seis estados: verde, blanco, cambio temprano, cambio, cambio tardío y rojo maduro.

La app de escritorio (Tkinter) analiza una imagen, una carpeta completa o la cámara en vivo, donde además se pueden tomar fotos (F) y grabar video (R).

## Estructura

```text
app/interfaz.py                  App de escritorio
app/detectar_madurez_yolo.py     Detección por línea de comandos
scripts/preparar_strawberry_ds.py  Convierte Strawberry-DS (Parquet) a formato YOLO
scripts/entrenar.py              Entrena el detector
EstadosFresas.spec               Empaquetado con PyInstaller
```

## Uso

```bash
pip install -r requirements.txt

# 1. Dataset: data/fuente/strawberry_ds.parquet → data/yolo
python scripts/preparar_strawberry_ds.py

# 2. Entrenamiento (pesos base yolo11n.pt)
python scripts/entrenar.py

# 3. Detección
python app/detectar_madurez_yolo.py --fuente foto.jpg
```

Para la app, copia los pesos entrenados (`runs/madurez_fresas_v1/weights/best.pt`) a `resources/madurez_fresas.pt` y ejecuta `python app/interfaz.py`. Para generar el ejecutable: `pyinstaller EstadosFresas.spec`.

Los pesos, el dataset y los builds no están en el repo.
