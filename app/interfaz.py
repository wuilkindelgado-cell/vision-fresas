"""Aplicación de escritorio para revisar el estado de maduración de fresas."""

from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import BOTH, LEFT, RIGHT, X, Button, Frame, Label, StringVar, Tk, filedialog, messagebox
from tkinter import ttk

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO


CLASES = {
    "verde": "Verde",
    "blanco": "Blanco",
    "cambio_temprano": "Cambio temprano",
    "cambio": "Cambio",
    "cambio_tardio": "Cambio tardío",
    "rojo_maduro": "Rojo maduro",
}
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def carpeta_recursos() -> Path:
    """Ubica los recursos tanto al ejecutar código como la aplicación instalada."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "resources"
    return Path(__file__).resolve().parents[1] / "resources"


def carpeta_capturas() -> Path:
    """Carpeta donde se guardan fotos y videos tomados desde la cámara en vivo."""
    carpeta = Path.home() / "Pictures" / "Capturas_fresas"
    try:
        carpeta.mkdir(parents=True, exist_ok=True)
    except OSError:
        carpeta = Path.home() / "Capturas_fresas"
        carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


class Aplicacion:
    """Interfaz simple para procesar fotos individuales o una carpeta."""

    def __init__(self, raiz: Tk) -> None:
        self.raiz = raiz
        self.raiz.title("Estados de maduración de fresas")
        self.raiz.geometry("630x380")
        self.raiz.resizable(False, False)
        self.estado = StringVar(value="Seleccione una imagen o una carpeta para empezar.")
        self.modelo: YOLO | None = None

        contenedor = Frame(raiz, padx=24, pady=22)
        contenedor.pack(fill=BOTH, expand=True)
        Label(contenedor, text="Estados de maduración de fresas", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        Label(
            contenedor,
            text="Resultados: verde, blanco, cambio temprano, cambio, cambio tardío y rojo maduro.",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(6, 18))

        botones = Frame(contenedor)
        botones.pack(fill=X)
        self.boton_imagen = Button(botones, text="Analizar imagen", width=22, command=self.elegir_imagen)
        self.boton_imagen.pack(side=LEFT, padx=(0, 12))
        self.boton_carpeta = Button(botones, text="Analizar carpeta", width=22, command=self.elegir_carpeta)
        self.boton_carpeta.pack(side=LEFT)
        self.boton_camara = Button(
            botones, text="Iniciar cámara en vivo", width=22, command=self.iniciar_camara
        )
        self.boton_camara.pack(side=LEFT, padx=(12, 0))

        selector = Frame(contenedor)
        selector.pack(fill=X, pady=(14, 0))
        Label(selector, text="Cámara:", font=("Segoe UI", 10)).pack(side=LEFT)
        self.camaras: list[int] = [0]
        self.camara_elegida = StringVar(value="Cámara 0")
        self.selector_camara = ttk.Combobox(
            selector, textvariable=self.camara_elegida, values=["Cámara 0"], state="readonly", width=18
        )
        self.selector_camara.pack(side=LEFT, padx=(8, 8))
        self.boton_buscar = Button(selector, text="Buscar cámaras", command=self.buscar_camaras)
        self.boton_buscar.pack(side=LEFT)
        self.raiz.after(300, self.buscar_camaras)

        Label(contenedor, textvariable=self.estado, justify=LEFT, wraplength=570, font=("Segoe UI", 10)).pack(anchor="w", pady=(16, 8))
        Label(
            contenedor,
            text="Las imágenes anotadas se guardan junto al archivo o carpeta elegidos, dentro de Resultados_fresas.",
            justify=LEFT,
            wraplength=570,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        Label(
            contenedor,
            text="Cámara en vivo: F o clic en FOTO = tomar foto, R o clic en GRABAR = grabar video, Q / Esc = terminar.\nSe guardan en Imágenes\\Capturas_fresas.",
            justify=LEFT,
            wraplength=570,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(12, 0))

    def buscar_camaras(self) -> None:
        """Detecta las cámaras conectadas (índices 0 a 5) sin bloquear la interfaz."""
        self.boton_buscar.config(state="disabled")
        self.boton_camara.config(state="disabled")
        self.estado.set("Buscando cámaras conectadas...")
        threading.Thread(target=self._detectar_camaras, daemon=True).start()

    def _detectar_camaras(self) -> None:
        encontradas = []
        for indice in range(6):
            cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
            try:
                if cap.isOpened() and cap.read()[0]:
                    encontradas.append(indice)
            finally:
                cap.release()
        self.raiz.after(0, self._camaras_listas, encontradas)

    def _camaras_listas(self, encontradas: list[int]) -> None:
        self.boton_buscar.config(state="normal")
        self.boton_camara.config(state="normal")
        if not encontradas:
            self.estado.set("No se detectaron cámaras. Conecte una y presione Buscar cámaras.")
            return
        self.camaras = encontradas
        nombres = [f"Cámara {i}" for i in encontradas]
        self.selector_camara.config(values=nombres)
        if self.camara_elegida.get() not in nombres:
            self.camara_elegida.set(nombres[0])
        self.estado.set(f"Se detectaron {len(encontradas)} cámara(s). Elija una e inicie la cámara en vivo.")

    def indice_camara(self) -> int:
        try:
            return int(self.camara_elegida.get().split()[-1])
        except ValueError:
            return 0

    def elegir_imagen(self) -> None:
        archivo = filedialog.askopenfilename(
            title="Seleccione una imagen de fresa",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if archivo:
            self.iniciar(Path(archivo))

    def elegir_carpeta(self) -> None:
        carpeta = filedialog.askdirectory(title="Seleccione una carpeta con imágenes")
        if carpeta:
            self.iniciar(Path(carpeta))

    def iniciar(self, fuente: Path) -> None:
        if fuente.is_dir() and not any(p.suffix.lower() in EXTENSIONES for p in fuente.iterdir() if p.is_file()):
            messagebox.showwarning("Sin imágenes", "La carpeta seleccionada no contiene imágenes compatibles.")
            return
        self.boton_imagen.config(state="disabled")
        self.boton_carpeta.config(state="disabled")
        self.boton_camara.config(state="disabled")
        self.estado.set("Analizando imágenes. Espere un momento...")
        threading.Thread(target=self.analizar, args=(fuente,), daemon=True).start()

    def iniciar_camara(self) -> None:
        """Abre la cámara predeterminada y muestra las detecciones en tiempo real."""
        self.boton_imagen.config(state="disabled")
        self.boton_carpeta.config(state="disabled")
        self.boton_camara.config(state="disabled")
        self.boton_buscar.config(state="disabled")
        self.estado.set("Cámara en vivo activa. Presione Q o Esc en la ventana de imagen para terminar.")
        threading.Thread(target=self.analizar_camara, args=(self.indice_camara(),), daemon=True).start()

    def analizar(self, fuente: Path) -> None:
        try:
            pesos = carpeta_recursos() / "madurez_fresas.pt"
            if not pesos.is_file():
                raise FileNotFoundError("No se encontraron los archivos necesarios para el análisis.")
            if self.modelo is None:
                self.modelo = YOLO(pesos)
            salida = (fuente.parent if fuente.is_file() else fuente) / "Resultados_fresas"
            self.modelo.predict(
                source=str(fuente), conf=0.25, imgsz=416, device="cpu", save=True,
                project=str(salida.parent), name=salida.name, exist_ok=True,
            )
            self.raiz.after(0, self.terminar, salida, None)
        except Exception as error:  # La interfaz debe informar fallos de archivos o imágenes.
            self.raiz.after(0, self.terminar, None, str(error))

    def analizar_camara(self, indice: int = 0) -> None:
        # DirectShow evita que Windows cierre la primera captura al iniciar la vista.
        camara = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        ventana = "Estados de maduración de fresas - cámara en vivo"
        try:
            if not camara.isOpened():
                raise RuntimeError(f"No se pudo acceder a la cámara {indice}.")
            pesos = carpeta_recursos() / "madurez_fresas.pt"
            if not pesos.is_file():
                raise FileNotFoundError("No se encontraron los archivos necesarios para el análisis.")
            if self.modelo is None:
                self.modelo = YOLO(pesos)
            cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
            carpeta = carpeta_capturas()
            pendientes = {"foto": False, "grabar": False}
            botones = {}  # nombre -> (x1, y1, x2, y2) del último cuadro dibujado

            def al_hacer_clic(evento, x, y, _flags, _param):
                if evento == cv2.EVENT_LBUTTONDOWN:
                    for nombre, (x1, y1, x2, y2) in botones.items():
                        if x1 <= x <= x2 and y1 <= y <= y2:
                            pendientes[nombre] = True

            cv2.setMouseCallback(ventana, al_hacer_clic)
            escritor = None
            aviso, aviso_hasta = "", 0.0
            fps, anterior = 15.0, time.time()
            while True:
                correcto, imagen = camara.read()
                if not correcto:
                    raise RuntimeError("No se pudo leer la imagen de la cámara.")
                resultado = self.modelo(imagen, conf=0.25, imgsz=416, device="cpu", verbose=False)[0]
                anotada = resultado.plot()
                ahora = time.time()
                fps = 0.9 * fps + 0.1 * (1.0 / max(ahora - anterior, 1e-3))
                anterior = ahora

                # Foto: se guarda el cuadro actual y el en vivo sigue sin pausa.
                if pendientes["foto"]:
                    pendientes["foto"] = False
                    archivo = carpeta / f"foto_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    ok, buf = cv2.imencode(".jpg", anotada)
                    if ok:
                        buf.tofile(str(archivo))
                        aviso = f"Foto guardada: {archivo.name}"
                    else:
                        aviso = "No se pudo guardar la foto"
                    aviso_hasta = ahora + 2.5

                # Grabación: alterna inicio/parada sin cerrar la cámara.
                if pendientes["grabar"]:
                    pendientes["grabar"] = False
                    if escritor is None:
                        archivo = carpeta / f"video_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                        alto, ancho = anotada.shape[:2]
                        escritor = cv2.VideoWriter(
                            str(archivo), cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, min(fps, 30.0)), (ancho, alto)
                        )
                        if escritor.isOpened():
                            aviso = f"Grabando: {archivo.name}"
                        else:
                            escritor = None
                            aviso = "No se pudo iniciar la grabación"
                    else:
                        escritor.release()
                        escritor = None
                        aviso = "Grabación guardada"
                    aviso_hasta = ahora + 2.5
                if escritor is not None:
                    escritor.write(anotada)

                vista = anotada.copy()
                alto, ancho = vista.shape[:2]
                if escritor is not None:
                    cv2.circle(vista, (ancho - 28, 28), 10, (0, 0, 255), -1)
                    cv2.putText(vista, "REC", (ancho - 88, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                etiquetas = {"foto": "FOTO (F)", "grabar": "DETENER (R)" if escritor is not None else "GRABAR (R)"}
                x = 10
                for nombre, texto in etiquetas.items():
                    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    x2, y1, y2 = x + tw + 20, alto - 44, alto - 10
                    cv2.rectangle(vista, (x, y1), (x2, y2), (40, 40, 40), -1)
                    cv2.rectangle(vista, (x, y1), (x2, y2), (255, 255, 255), 1)
                    cv2.putText(vista, texto, (x + 10, y2 - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    botones[nombre] = (x, y1, x2, y2)
                    x = x2 + 10
                if ahora < aviso_hasta:
                    cv2.putText(vista, aviso, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow(ventana, vista)

                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
                if tecla in (ord("f"), ord("F"), 32):
                    pendientes["foto"] = True
                elif tecla in (ord("r"), ord("R")):
                    pendientes["grabar"] = True
                if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                    break
            self.raiz.after(0, self.terminar_camara, None)
        except Exception as error:
            self.raiz.after(0, self.terminar_camara, str(error))
        finally:
            if "escritor" in locals() and escritor is not None:
                escritor.release()
            camara.release()
            cv2.destroyAllWindows()

    def terminar_camara(self, error: str | None) -> None:
        self.boton_buscar.config(state="normal")
        self.boton_imagen.config(state="normal")
        self.boton_carpeta.config(state="normal")
        self.boton_camara.config(state="normal")
        if error:
            self.estado.set("No se pudo iniciar la cámara.")
            messagebox.showerror("Error de cámara", error)
            return
        self.estado.set("Cámara en vivo finalizada.")

    def terminar(self, salida: Path | None, error: str | None) -> None:
        self.boton_imagen.config(state="normal")
        self.boton_carpeta.config(state="normal")
        self.boton_camara.config(state="normal")
        if error:
            self.estado.set("No se pudo completar el análisis.")
            messagebox.showerror("Error", error)
            return
        self.estado.set(f"Listo. Resultados guardados en:\n{salida}")
        if messagebox.askyesno("Análisis terminado", "El análisis terminó. ¿Desea abrir la carpeta de resultados?"):
            os.startfile(salida)  # type: ignore[attr-defined]


def main() -> None:
    raiz = Tk()
    Aplicacion(raiz)
    raiz.mainloop()


if __name__ == "__main__":
    main()
