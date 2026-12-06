"""Generación de embeddings y caché local.

El modelo por defecto (E5) exige prefijos distintos para pasajes y consultas.
La caché se guarda en disco y solo se reutiliza cuando la huella coincide.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

try:
    from .config import RUTA_EMBEDDINGS, RUTA_HUELLA
except ImportError:  # ejecución directa como script
    from config import RUTA_EMBEDDINGS, RUTA_HUELLA

# Los modelos se cargan una sola vez para no repetir la descarga en memoria.
_modelos_en_memoria = {}


def es_modelo_e5(modelo):
    """Indica si el modelo necesita los prefijos 'passage:' y 'query:'."""
    return "e5" in str(modelo).lower()


def preparar_texto(texto, modelo, es_consulta=False):
    """Añade el prefijo que exige E5, si corresponde."""
    if not es_modelo_e5(modelo):
        return texto
    prefijo = "query: " if es_consulta else "passage: "
    return prefijo + texto


def obtener_modelo_embeddings(modelo):
    """Carga un SentenceTransformer y lo reutiliza en llamadas posteriores."""
    if modelo not in _modelos_en_memoria:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Falta 'sentence-transformers'. Instala las dependencias de requirements.txt."
            ) from error
        print(f"[+] Cargando modelo de embeddings '{modelo}'...")
        _modelos_en_memoria[modelo] = SentenceTransformer(modelo)
    return _modelos_en_memoria[modelo]


def generar_embeddings(chunks, modelo):
    """Genera un vector por chunk usando el prefijo de pasaje del modelo."""
    cargado = obtener_modelo_embeddings(modelo)
    textos = [preparar_texto(chunk["texto"], modelo) for chunk in chunks]
    vectores = cargado.encode(textos, show_progress_bar=False, convert_to_numpy=True)
    vectores = np.asarray(vectores, dtype=np.float32)
    print(f"[OK] {len(vectores)} embeddings generados (dimensión {vectores.shape[1]})")
    return vectores


def calcular_huella(chunks, configuracion):
    """Crea una huella única del corpus y de la configuración usada."""
    datos = {
        "configuracion": configuracion,
        "cantidad_chunks": len(chunks),
        "textos": [chunk["texto"] for chunk in chunks],
    }
    contenido = json.dumps(datos, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(contenido).hexdigest()


def cargar_embeddings(huella, cantidad):
    """Carga los vectores guardados solo si la huella y el tamaño coinciden."""
    if not RUTA_EMBEDDINGS.exists() or not RUTA_HUELLA.exists():
        return None
    try:
        with RUTA_HUELLA.open("r", encoding="utf-8") as archivo:
            huella_guardada = json.load(archivo).get("huella")
        if huella_guardada != huella:
            return None
        vectores = np.load(RUTA_EMBEDDINGS)
        if vectores.shape[0] != cantidad:
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None

    print(f"[OK] Embeddings cargados desde caché ({vectores.shape[0]} vectores)")
    return np.asarray(vectores, dtype=np.float32)


def guardar_embeddings(vectores, huella):
    """Guarda los vectores y su huella para reutilizarlos en otra ejecución."""
    RUTA_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
    np.save(RUTA_EMBEDDINGS, vectores)
    with RUTA_HUELLA.open("w", encoding="utf-8") as archivo:
        json.dump({"huella": huella}, archivo)
    print(f"[OK] Embeddings guardados en {RUTA_EMBEDDINGS}")
