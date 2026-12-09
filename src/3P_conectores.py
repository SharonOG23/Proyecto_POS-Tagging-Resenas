"""
CONECTORES: traducen el trabajo de los compañeros al formato que espera el motor del chatbot.

    RAG          src/rag_utils.py          -> buscar_chunks(pregunta, top_k)  -> lista de chunks "planos"
    Fine-tuning  src/finetuning_utils.py   -> clasificar(texto)               -> {"etiqueta", "confianza"}

Si el RAG o el modelo reales no se pueden cargar (falta el índice, el modelo, una librería...), se usa la
versión de prueba de src/mocks.py y se deja el motivo en ERRORES. Así la app nunca se cae, y la barra superior
del chat y verificar_integracion.py muestran claramente qué es "real" y qué es "demo".
"""
import json
import logging
import os
from pathlib import Path

from app import config as cfg
mocks = cfg.importar("mocks")

log = logging.getLogger("chatbot")

ESTADO = {"rag": "demo", "clasificador": "demo"}   # pasa a "real" cuando carga el de los compañeros
ERRORES = {"rag": "", "clasificador": ""}            # por qué no cargó el real (si no cargó)
CAMPOS_OBLIGATORIOS = ["texto", "titulo_obra", "genero_principal", "calificacion",
                       "polaridad", "origen_texto", "fuente", "spoiler", "score"]

_cache = {"rag": None, "clf": None, "rag_intentado": False, "clf_intentado": False}


# ------------------------------------------------------------------------------ RAG
def _rag_real():
    if _cache["rag_intentado"]:
        return _cache["rag"]
    _cache["rag_intentado"] = True
    if cfg.FORZAR_MOCK:
        ERRORES["rag"] = "FORZAR_MOCK=1"
        return None
    try:
        import faiss
        R = cfg.importar("rag_utils")               # importa src/RAG/config.py de los compañeros
        if not Path(R.RUTA_INDICE).exists() or not Path(R.RUTA_METADATOS).exists():
            raise FileNotFoundError(f"No existe el índice FAISS ({R.RUTA_INDICE}). Corran primero el pipeline del RAG.")
        indice = faiss.read_index(str(R.RUTA_INDICE))
        with open(R.RUTA_METADATOS, encoding="utf-8") as f:
            chunks = json.load(f)["chunks"]
        _cache["rag"] = {"R": R, "indice": indice, "chunks": chunks, "modelo": R.MODELO_EMBEDDINGS}
        ESTADO["rag"], ERRORES["rag"] = "real", ""
        log.info("RAG real cargado: %d chunks, modelo %s", len(chunks), R.MODELO_EMBEDDINGS)
    except Exception as e:
        ERRORES["rag"] = f"{type(e).__name__}: {e}"
        log.warning("RAG real no disponible (%s). Se usa el de prueba.", ERRORES["rag"])
    return _cache["rag"]


def _aplanar(r: dict) -> dict:
    """{'texto','score','metadatos':{...}}  ->  chunk plano con las llaves que usa el motor."""
    m = r.get("metadatos", {}) or {}
    spoiler = m.get("spoiler", m.get("is_spoiler", False))
    return {
        "texto": r.get("texto", ""), "score": r.get("score", 0.0),
        "titulo_obra": m.get("titulo_obra", "Desconocido"), "genero_principal": m.get("genero_principal", ""),
        "calificacion": m.get("calificacion"), "polaridad": m.get("polaridad", ""),
        "origen_texto": m.get("origen_texto", ""), "fuente": m.get("fuente", ""),
        "spoiler": str(spoiler).strip().lower() in ("true", "1", "si", "sí"),
    }


def buscar_chunks(pregunta: str, top_k: int = 5) -> list:
    rag = _rag_real()
    if rag is None:
        return mocks.buscar_chunks(pregunta, top_k)
    res = rag["R"].recuperar_chunks(pregunta, rag["indice"], rag["chunks"], rag["modelo"], top_k)
    return [_aplanar(r) for r in res]


# ------------------------------------------------------------------------------ Fine-tuning
def _clf_real():
    if _cache["clf_intentado"]:
        return _cache["clf"]
    _cache["clf_intentado"] = True
    if cfg.FORZAR_MOCK:
        ERRORES["clasificador"] = "FORZAR_MOCK=1"
        return None
    try:
        F = cfg.importar("finetuning_utils")
        candidatas = [Path(p) for p in (os.getenv("RUTA_MODELO_CLASIFICADOR"), getattr(F, "SALIDA_MODELO", None), cfg.RUTA_MODELO) if p]
        ruta = next((r for r in candidatas if (r / "config.json").exists()), None)
        if ruta is None:
            raise FileNotFoundError("No encuentro el modelo entrenado. Busqué en: " + " | ".join(str(r) for r in candidatas))
        if str(F.LINEA).upper() != cfg.LINEA:
            log.warning("El modelo se entrenó con LINEA=%s pero el chatbot usa LINEA=%s", F.LINEA, cfg.LINEA)
        _cache["clf"] = {"F": F, "clf": F.cargar_clasificador(str(ruta))}
        ESTADO["clasificador"], ERRORES["clasificador"] = "real", ""
        log.info("Clasificador real cargado desde %s", ruta)
    except Exception as e:
        ERRORES["clasificador"] = f"{type(e).__name__}: {e}"
        log.warning("Clasificador real no disponible (%s). Se usa el de prueba.", ERRORES["clasificador"])
    return _cache["clf"]


def clasificar(texto: str) -> dict:
    c = _clf_real()
    if c is None:
        return mocks.clasificar(texto)
    etiqueta, confianza = c["F"].clasificar(c["clf"], texto)
    if confianza < cfg.UMBRAL_CLASIFICADOR:       # poca seguridad -> no filtrar
        etiqueta = None
    return {"etiqueta": etiqueta, "confianza": float(confianza)}


def precargar() -> dict:
    """Intenta cargar el RAG y el clasificador reales (para que la primera pregunta no tarde). Devuelve ESTADO."""
    _rag_real()
    _clf_real()
    return ESTADO
