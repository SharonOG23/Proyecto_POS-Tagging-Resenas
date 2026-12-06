"""Índice FAISS y recuperación de los chunks más relevantes.

Los vectores se normalizan y se guardan en un IndexFlatIP, de modo que el
producto interno equivale a una similitud por coseno. Chunks y vectores se
guardan en el mismo orden para conservar la correspondencia.
"""

from __future__ import annotations

import json

import faiss
import numpy as np

try:
    from .config import RUTA_INDICE, RUTA_METADATOS
    from .embeddings import obtener_modelo_embeddings, preparar_texto
except ImportError:  # ejecución directa como script
    from config import RUTA_INDICE, RUTA_METADATOS
    from embeddings import obtener_modelo_embeddings, preparar_texto


def crear_indice(vectores):
    """Crea un índice FAISS de producto interno con vectores normalizados."""
    vectores = np.ascontiguousarray(vectores, dtype=np.float32).copy()
    faiss.normalize_L2(vectores)
    indice = faiss.IndexFlatIP(vectores.shape[1])
    indice.add(vectores)
    print(f"[OK] Índice FAISS creado: {indice.ntotal} vectores de {vectores.shape[1]} dimensiones")
    return indice


def guardar_indice(indice, chunks, configuracion, huella):
    """Guarda el índice, los chunks y la configuración utilizada."""
    RUTA_INDICE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(indice, str(RUTA_INDICE))
    with RUTA_METADATOS.open("w", encoding="utf-8") as archivo:
        json.dump(
            {"configuracion": configuracion, "huella": huella, "chunks": chunks},
            archivo,
            ensure_ascii=False,
        )
    print(f"[OK] Índice, chunks y metadatos guardados en {RUTA_INDICE.parent}")


def cargar_indice(configuracion, huella):
    """Carga el índice cacheado solo si coincide con la configuración actual."""
    if not RUTA_INDICE.exists() or not RUTA_METADATOS.exists():
        return None, None
    try:
        with RUTA_METADATOS.open("r", encoding="utf-8") as archivo:
            datos = json.load(archivo)
        if datos.get("configuracion") != configuracion or datos.get("huella") != huella:
            return None, None
        indice = faiss.read_index(str(RUTA_INDICE))
        chunks = datos["chunks"]
        if indice.ntotal != len(chunks):
            return None, None
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None, None

    print(f"[OK] Índice FAISS cargado desde caché ({indice.ntotal} vectores)")
    return indice, chunks


def recuperar_chunks(pregunta, indice, chunks, modelo, top_k):
    """Devuelve los Top-K chunks con texto, puntaje y metadatos."""
    if top_k <= 0 or indice.ntotal == 0:
        return []

    consulta = preparar_texto(str(pregunta).strip(), modelo, es_consulta=True)
    cargado = obtener_modelo_embeddings(modelo)
    vector = cargado.encode([consulta], show_progress_bar=False, convert_to_numpy=True)
    vector = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(vector)

    cantidad = min(top_k, indice.ntotal)
    distancias, posiciones = indice.search(vector, cantidad)

    resultados = []
    for distancia, posicion in zip(distancias[0], posiciones[0]):
        if posicion < 0:
            continue
        chunk = chunks[int(posicion)]
        resultados.append({
            "texto": chunk["texto"],
            "score": float(distancia),  # Con IndexFlatIP ya es la similitud coseno.
            "metadatos": chunk["metadatos"],
        })
    return resultados
