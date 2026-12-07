"""Configuración de la Capa 1 del pipeline RAG.

Este módulo lee el archivo atlas-credentials.env y concentra las rutas,
los modelos y los valores por defecto. Los demás módulos importan esta
configuración en lugar de repetir las mismas constantes.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # permite importar el pipeline sin python-dotenv
    def load_dotenv(_ruta):
        """No hace nada cuando la librería no está instalada."""
        return False

try:
    import certifi

    RUTA_CERTIFICADOS = certifi.where()
except ImportError:
    RUTA_CERTIFICADOS = None


def _entero_entorno(nombre: str, defecto: int) -> int:
    """Lee un entero del entorno; si no es válido, devuelve el valor por defecto."""
    try:
        return int(os.getenv(nombre, str(defecto)))
    except (TypeError, ValueError):
        return defecto


def _booleano_entorno(nombre: str, defecto: bool) -> bool:
    """Lee un sí/no del entorno y lo convierte en booleano."""
    valor = os.getenv(nombre)
    if valor is None:
        return defecto
    return valor.strip().lower() in {"1", "true", "si", "sí", "yes"}


# Rutas del proyecto. Este archivo vive en <raíz>/src/RAG/.
RAIZ = Path(__file__).resolve().parents[2]
RUTA_ENV = RAIZ / "atlas-credentials.env"
RUTA_CSV = RAIZ / "data" / "processed" / "movies_unificado.csv"

CARPETA_CACHE = Path(__file__).resolve().parent / "cache"
RUTA_EMBEDDINGS = CARPETA_CACHE / "embeddings.npy"
RUTA_HUELLA = CARPETA_CACHE / "huella.json"
RUTA_INDICE = CARPETA_CACHE / "indice.faiss"
RUTA_METADATOS = CARPETA_CACHE / "metadatos.json"

# La llamada a load_dotenv permite ejecutar el pipeline sin exportar variables a mano.
load_dotenv(RUTA_ENV)

DB_POR_DEFECTO = "movies_db"
COLECCION_POR_DEFECTO = "resenas"

# Modelo de embeddings por defecto y alternativa (no requiere cambiar el pipeline).
MODELO_EMBEDDINGS = os.getenv("MODELO_EMBEDDINGS", "intfloat/multilingual-e5-small")
MODELO_EMBEDDINGS_ALTERNATIVO = "paraphrase-multilingual-MiniLM-L12-v2"

# Generación: Ollama por defecto; los otros proveedores se eligen por entorno.
MODELO_LLM = os.getenv("MODELO_LLM", "qwen3:4b")
MODELO_LLM_LIGERO = "qwen3:1.7b"
PROVEEDOR_LLM = os.getenv("PROVEEDOR_LLM", "ollama")
URL_OLLAMA = os.getenv("URL_OLLAMA", "http://localhost:11434")

# Fuente del corpus: "mongo" (Atlas) o "csv" (respaldo).
FUENTE_DATOS = os.getenv("FUENTE_DATOS", "mongo").strip().lower()
PERMITIR_FALLBACK_CSV = _booleano_entorno("PERMITIR_FALLBACK_CSV", True)

# Parámetros del pipeline.
TOP_K = _entero_entorno("TOP_K", 5)
# COMENTARIO: 'auto' compara ambas estrategias y usa la mejor en cada ejecución.
# Para forzar una: ESTRATEGIA_CHUNKING=ventanas o --estrategia ventanas.
ESTRATEGIA_CHUNKING = os.getenv("ESTRATEGIA_CHUNKING", "auto").strip().lower()
ORACIONES_POR_VENTANA = _entero_entorno("ORACIONES_POR_VENTANA", 4)
SOLAPAMIENTO_ORACIONES = _entero_entorno("SOLAPAMIENTO_ORACIONES", 1)

# La ventana de oraciones se mantiene entre 3 y 5: con menos se pierde contexto
# y con más los fragmentos dejan de ser útiles para la recuperación.
MIN_ORACIONES_VENTANA = _entero_entorno("MIN_ORACIONES_VENTANA", 3)
MAX_ORACIONES_VENTANA = _entero_entorno("MAX_ORACIONES_VENTANA", 5)

# Chunking fijo por caracteres.
# Valor por defecto reducido (50) para que, sobre el corpus actual de reseñas
# cortas (~54 caracteres promedio), la estrategia fija sí divida los textos y
# se aprecien diferencias con las otras estrategias. Se puede cambiar con:
#   --tamano-chunk-fijo N --solapamiento-chunk-fijo M
TAMANO_CHUNK_FIJO = _entero_entorno("TAMANO_CHUNK_FIJO", 50)
SOLAPAMIENTO_CHUNK_FIJO = _entero_entorno("SOLAPAMIENTO_CHUNK_FIJO", 10)


def normalizar_ventana(oraciones_por_ventana=None, solapamiento=None):
    """Ajusta el tamaño de la ventana y el solape a valores válidos.

    Devuelve (tamano, solape). Lo usan tanto la creación de chunks como la
    huella de caché, para que ambos trabajen siempre con los mismos valores.
    """
    try:
        tamano = (
            ORACIONES_POR_VENTANA
            if oraciones_por_ventana is None
            else int(oraciones_por_ventana)
        )
    except (TypeError, ValueError):
        tamano = ORACIONES_POR_VENTANA
    tamano = min(MAX_ORACIONES_VENTANA, max(MIN_ORACIONES_VENTANA, tamano))

    try:
        solape = (
            SOLAPAMIENTO_ORACIONES if solapamiento is None else int(solapamiento)
        )
    except (TypeError, ValueError):
        solape = SOLAPAMIENTO_ORACIONES
    solape = min(tamano - 1, max(0, solape))
    return tamano, solape


def parametros_chunking(
    estrategia=None,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Devuelve los parámetros efectivos de chunking para la huella de caché."""
    nombre = (estrategia or ESTRATEGIA_CHUNKING).strip().lower()
    if nombre == "ventanas":
        tamano, solape = normalizar_ventana(oraciones_por_ventana, solapamiento)
        return {
            "estrategia": nombre,
            "oraciones_por_ventana": tamano,
            "solapamiento_oraciones": solape,
        }
    if nombre == "fijo":
        try:
            tamano = TAMANO_CHUNK_FIJO if tamano_chunk_fijo is None else int(tamano_chunk_fijo)
        except (TypeError, ValueError):
            tamano = TAMANO_CHUNK_FIJO
        tamano = max(1, tamano)
        try:
            solape = SOLAPAMIENTO_CHUNK_FIJO if solapamiento_chunk_fijo is None else int(solapamiento_chunk_fijo)
        except (TypeError, ValueError):
            solape = SOLAPAMIENTO_CHUNK_FIJO
        solape = min(tamano - 1, max(0, solape))
        return {
            "estrategia": nombre,
            "tamano_chunk": tamano,
            "solapamiento_chunk": solape,
        }
    return {"estrategia": nombre}


# El corpus usa nombres distintos según la carga. Estos alias los unifican.
ALIAS_CAMPOS = {
    "titulo_obra": ["titulo_obra", "primaryTitle", "titulo", "title"],
    "genero_principal": ["genero_principal", "main_genre", "genre", "genero"],
    "calificacion": ["calificacion", "rating", "valoracion"],
    "polaridad": ["polaridad", "valoracion", "sent_beto_label", "sentimiento"],
    "origen_texto": ["origen_texto", "origen", "Fuente"],
    "texto": ["review_summary_es", "review_text_es", "review_summary", "texto_es", "texto"],
    "id_resena": ["id_resena", "movie_id", "_id"],
}

# Metadatos obligatorios que acompañan a cada chunk durante todo el pipeline.
CAMPOS_METADATOS = (
    "titulo_obra",
    "genero_principal",
    "calificacion",
    "polaridad",
    "origen_texto",
)
