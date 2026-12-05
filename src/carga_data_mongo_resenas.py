"""
Importador de la comparación NLTK vs spaCy a MongoDB Atlas
(base `movies_db`, colección `resenas`).

Lee el CSV generado por comparador_nltk_spacy.py y guarda un documento por reseña:
    data/results/comparacion_spacy_nltk.csv

Columnas del CSV:
    - Las del corpus (movie_id, primaryTitle, review_summary, rating, genre, ...,
      review_summary_es, sent_beto_label, ...)
    - Las de la comparación (tokens_nltk, pos_tags_nltk, entidades_nltk, ...,
      tokens_spacy, ..., coincidencia_tokens, entidades_en_comun)

Estructura de cada documento:
    {
      "_id": ObjectId(...),
      "indice_csv": 0,                          # posición de la reseña en el CSV
      "movie_id": "tt0111161", "primaryTitle": "...", "rating": 10.0,
      "is_spoiler": false, "review_summary_es": "...", "sent_beto_label": "POS", ...
      "nltk": {
        "tokens": ["Johnny", "Depp", ...],
        "pos_tags": [{"token": "Johnny", "pos": "NOUN"}, ...],
        "entidades": [{"texto": "Johnny Depp", "tipo": "PER"}, ...],
        "organizaciones": ["ONU"],
        "lemas": ["johnny", "depp", ...],
        "texto_lematizado": "johnny depp ...",
        "cantidad_tokens": 15
      },
      "spacy": { ...mismos campos que nltk... },
      "comparacion": {
        "coincidencia_tokens": true,
        "entidades_en_comun": [{"texto": "París", "tipo": "LOC"}]
      }
    }

    En el CSV las listas vienen como texto ("['a', 'b']") y las entidades como
    "Johnny Depp (PER); París (LOC)". Aquí se convierten a listas / subdocumentos
    reales para poder consultarlas en Mongo, por ejemplo:
        db.resenas.find({"spacy.entidades.tipo": "ORG"})
        db.resenas.find({"comparacion.coincidencia_tokens": false})
    "sin entidades" se guarda como lista vacía [].

Instalación:
    pip install pymongo python-dotenv pandas certifi
    pip install "pymongo[srv]"      # solo si usas una URI "mongodb+srv://" (Atlas)

Configuración (archivo atlas-credentials.env en la raíz del proyecto):
    MONGO_URI=mongodb+srv://usuario:clave@cluster0.xxxxx.mongodb.net/
    MONGO_DB=movies_db                     # opcional (por defecto movies_db)
    MONGO_COLLECTION=resenas               # opcional (por defecto resenas)

    Nota: es la misma colección 'resenas' de MongoDB_importador.py. Si ya tiene
    documentos de ese importador, se avisa antes de importar: como el _id se
    calcula distinto, las reseñas quedarían repetidas. En ese caso use --vaciar
    (borra la colección y vuelve a importar) o --coleccion para otra colección.

Uso:
    python src/cargar_mongo_comparacion.py --diagnostico   # columnas del CSV y cómo se importan
    python src/cargar_mongo_comparacion.py --dry-run       # solo prepara y muestra un documento
    python src/cargar_mongo_comparacion.py --limite 100    # importa solo las 100 primeras (prueba)
    python src/cargar_mongo_comparacion.py --vaciar        # borra la colección y vuelve a importar
    python src/cargar_mongo_comparacion.py                 # importa

Es IDEMPOTENTE: la importación hace "upsert" por _id, así que puedes ejecutarla
varias veces sin duplicar documentos.
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from bson import ObjectId
from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient, ReplaceOne
from pymongo.errors import PyMongoError

try:  # certificados actualizados (evita fallos de TLS en algunos Windows)
    import certifi
    _TLS_CA = certifi.where()
except ImportError:
    _TLS_CA = None

# Las columnas de tokens / POS pueden ser textos muy largos
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------

# Este script vive en <RAIZ>/src/, así que la raíz del proyecto está un nivel arriba.
RAIZ = Path(__file__).resolve().parents[1]
RUTA_ENV = RAIZ / "atlas-credentials.env"
CSV_ENTRADA = RAIZ / "data" / "results" / "comparacion_spacy_nltk.csv"

DB_POR_DEFECTO = "movies_db"
COLECCION_POR_DEFECTO = "resenas"

SIN_ENTIDADES = "sin entidades"

# --------------------------------------------------------------------------
# Campos y tipos
# --------------------------------------------------------------------------
# Columnas de la comparación: columna del CSV -> (campo en Mongo, tipo).
# Un punto en el nombre del campo crea un subdocumento ("nltk.tokens" -> {"nltk": {"tokens": ...}}).
CAMPOS_COMPARACION = {
    # NLTK
    "tokens_nltk":            ("nltk.tokens",            "lista"),
    "pos_tags_nltk":          ("nltk.pos_tags",          "pos"),
    "entidades_nltk":         ("nltk.entidades",         "entidades"),
    "organizaciones_nltk":    ("nltk.organizaciones",    "lista_texto"),
    "lemas_nltk":             ("nltk.lemas",             "lista"),
    "texto_lematizado_nltk":  ("nltk.texto_lematizado",  "texto"),
    "cantidad_tokens_nltk":   ("nltk.cantidad_tokens",   "entero"),
    # spaCy
    "tokens_spacy":           ("spacy.tokens",           "lista"),
    "pos_tags_spacy":         ("spacy.pos_tags",         "pos"),
    "entidades_spacy":        ("spacy.entidades",        "entidades"),
    "organizaciones_spacy":   ("spacy.organizaciones",   "lista_texto"),
    "lemas_spacy":            ("spacy.lemas",            "lista"),
    "texto_lematizado_spacy": ("spacy.texto_lematizado", "texto"),
    "cantidad_tokens_spacy":  ("spacy.cantidad_tokens",  "entero"),
    # Comparación
    "coincidencia_tokens":    ("comparacion.coincidencia_tokens", "booleano"),
    "entidades_en_comun":     ("comparacion.entidades_en_comun",  "entidades"),
}

# Columnas del corpus con tipo no textual (las demás se guardan como texto, con su mismo nombre)
TIPOS_CORPUS = {
    "rating":               "decimal",
    "is_spoiler":           "booleano",
    "sent_multi_estrellas": "entero",
    "sent_multi_score":     "decimal",
    "sent_beto_score":      "decimal",
}

# Valores que significan "no hay dato"
DESCONOCIDO = {"desconocido", "nan", "none", "null", ""}


# --------------------------------------------------------------------------
# Conversión de valores del CSV a tipos de Mongo
# --------------------------------------------------------------------------
def _vacio(valor: Any) -> bool:
    """True si el valor es None, NaN, texto en blanco o 'desconocido'."""
    if valor is None:
        return True
    if isinstance(valor, float) and valor != valor:  # NaN
        return True
    return isinstance(valor, str) and valor.strip().lower() in DESCONOCIDO


def _entero(valor: Any) -> Optional[int]:
    try:
        return int(float(valor))
    except (TypeError, ValueError):
        return None


def _decimal(valor: Any) -> Optional[float]:
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


def _booleano(valor: Any) -> Optional[bool]:
    texto = str(valor).strip().lower()
    if texto in {"true", "1", "si", "sí", "yes"}:
        return True
    if texto in {"false", "0", "no"}:
        return False
    return None


def _literal(valor: Any) -> Optional[list]:
    """Convierte el texto "['a', 'b']" o "[('a', 'NOUN')]" en una lista de Python."""
    try:
        datos = ast.literal_eval(str(valor).strip())
    except (ValueError, SyntaxError):
        return None
    return list(datos) if isinstance(datos, (list, tuple)) else None


def _lista(valor: Any) -> List[str]:
    datos = _literal(valor)
    return [str(x) for x in datos] if datos is not None else []


def _pos(valor: Any) -> List[Dict[str, str]]:
    """[('Johnny', 'NOUN'), ...] -> [{"token": "Johnny", "pos": "NOUN"}, ...]"""
    datos = _literal(valor) or []
    return [
        {"token": str(par[0]), "pos": str(par[1])}
        for par in datos
        if isinstance(par, (list, tuple)) and len(par) == 2
    ]


_RE_ENTIDAD = re.compile(r"^(.*)\s+\(([^()]+)\)$")


def _entidades(valor: Any) -> List[Dict[str, str]]:
    """'Johnny Depp (PER); París (LOC)' -> [{"texto": "Johnny Depp", "tipo": "PER"}, ...]"""
    texto = str(valor).strip()
    if not texto or texto.lower() == SIN_ENTIDADES:
        return []
    resultado = []
    for parte in texto.split("; "):
        m = _RE_ENTIDAD.match(parte.strip())
        if m:
            resultado.append({"texto": m.group(1).strip(), "tipo": m.group(2).strip()})
        elif parte.strip():
            resultado.append({"texto": parte.strip(), "tipo": None})
    return resultado


def _lista_texto(valor: Any) -> List[str]:
    """'ONU; Disney' -> ["ONU", "Disney"]  |  'sin entidades' -> []"""
    texto = str(valor).strip()
    if not texto or texto.lower() == SIN_ENTIDADES:
        return []
    return [p.strip() for p in texto.split("; ") if p.strip()]


# Tipos de lista: si el valor está vacío se guarda [] (no null)
_TIPOS_LISTA = {"lista", "pos", "entidades", "lista_texto"}

CONVERSORES = {
    "texto":       lambda v: str(v).strip(),
    "entero":      _entero,
    "decimal":     _decimal,
    "booleano":    _booleano,
    "lista":       _lista,
    "pos":         _pos,
    "entidades":   _entidades,
    "lista_texto": _lista_texto,
}


def _anidar(doc_plano: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convierte claves con punto en subdocumentos:
        {"nltk.tokens": [...]} -> {"nltk": {"tokens": [...]}}
    """
    resultado: Dict[str, Any] = {}
    for clave, valor in doc_plano.items():
        partes = clave.split(".")
        destino = resultado
        for p in partes[:-1]:
            destino = destino.setdefault(p, {})
        destino[partes[-1]] = valor
    return resultado


def _id_determinista(doc: Dict[str, Any]) -> ObjectId:
    """
    ObjectId estable generado a partir de indice_csv + movie_id + reseña.
    Así re-importar el mismo CSV no duplica documentos.
    """
    claves = ("indice_csv", "movie_id", "review_summary")
    base = "|".join(str(doc.get(k, "")) for k in claves)
    return ObjectId(hashlib.sha1(base.encode("utf-8")).digest()[:12])


# --------------------------------------------------------------------------
# Clase principal
# --------------------------------------------------------------------------
class MongoComparacion:
    """Conecta a MongoDB (credenciales en .env) e importa la comparación NLTK vs spaCy."""

    def __init__(
        self,
        ruta_env: Path = RUTA_ENV,
        ruta_csv: Path = CSV_ENTRADA,
        coleccion: Optional[str] = None,
    ):
        self.ruta_env = Path(ruta_env)
        self.ruta_csv = Path(ruta_csv)
        self.nombre_coleccion = coleccion
        self.client: Optional[MongoClient] = None
        self.db = None
        self.coleccion = None

    # ---------------- Conexión ----------------
    def conectar(self) -> "MongoComparacion":
        """Lee el .env, se conecta y comprueba que el servidor responde."""
        if not self.ruta_env.exists():
            raise FileNotFoundError(f"No se encontró el archivo de credenciales en {self.ruta_env}")
        load_dotenv(self.ruta_env)

        # Se acepta MONGO_URI y algunos nombres alternativos habituales
        uri = os.getenv("MONGO_URI") or os.getenv("MONGODB_URI") or os.getenv("ATLAS_URI")
        if not uri:
            raise ValueError(
                f"Falta la variable MONGO_URI en {self.ruta_env.name} "
                "(también se aceptan MONGODB_URI y ATLAS_URI)"
            )
        nombre_db = os.getenv("MONGO_DB", DB_POR_DEFECTO)
        nombre_col = (
            self.nombre_coleccion
            or os.getenv("MONGO_COLLECTION")
            or COLECCION_POR_DEFECTO
        )

        opciones: Dict[str, Any] = {"serverSelectionTimeoutMS": 10000}
        if _TLS_CA and uri.startswith("mongodb+srv://"):
            opciones["tlsCAFile"] = _TLS_CA

        try:
            self.client = MongoClient(uri, **opciones)
            self.client.admin.command("ping")  # MongoClient conecta de forma perezosa: forzamos
        except PyMongoError as e:
            # No se imprime la URI para no filtrar usuario/clave en pantalla o logs
            pista = ""
            if "TLSV1_ALERT_INTERNAL_ERROR" in str(e) or "SSL handshake failed" in str(e):
                pista = (
                    "\n    -> Atlas cortó la conexión TLS. Revisa en Atlas que tu IP esté en "
                    "Network Access (Active) y que el clúster no esté pausado."
                )
            raise ConnectionError(f"No se pudo conectar a MongoDB: {type(e).__name__}{pista}") from e

        self.db = self.client[nombre_db]
        self.coleccion = self.db[nombre_col]
        print(f"[✓] Conectado a MongoDB -> {nombre_db}.{nombre_col}")
        return self

    def cerrar(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def __enter__(self) -> "MongoComparacion":
        return self.conectar()

    def __exit__(self, *exc):
        self.cerrar()

    # ---------------- Lectura del CSV ----------------
    def _leer_csv(self) -> pd.DataFrame:
        if not self.ruta_csv.exists():
            raise FileNotFoundError(f"No se encontró el archivo: {self.ruta_csv}")
        # Todo como texto: la conversión de tipos se hace después, campo a campo
        df = pd.read_csv(self.ruta_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        # Limpia los nombres de columna (BOM, espacios, comillas)
        df.columns = [str(c).replace("﻿", "").strip().strip("\"'").strip() for c in df.columns]
        # Mongo no admite '.' ni '$' al inicio en los nombres de campo
        df.columns = [c.replace(".", "_").lstrip("$") for c in df.columns]
        return df

    def cargar_datos(self, limite: Optional[int] = None) -> pd.DataFrame:
        """Lee el CSV y agrega indice_csv (posición de la reseña en el archivo)."""
        df = self._leer_csv()
        print(f"[+] {self.ruta_csv.name}: {len(df):,} filas, {len(df.columns)} columnas")

        faltan = [c for c in CAMPOS_COMPARACION if c not in df.columns]
        if faltan:
            print(f"[!] Columnas de la comparación que no están en el CSV (se omiten): {faltan}")
            print("    Ejecuta con --diagnostico para ver los nombres reales de las columnas.")

        if "indice_csv" not in df.columns:
            df.insert(0, "indice_csv", [str(i) for i in range(len(df))])
        return df.head(limite) if limite else df

    def _destino(self, columna: str):
        """Devuelve (campo en Mongo, tipo) para una columna del CSV."""
        if columna == "indice_csv":
            return "indice_csv", "entero"
        if columna in CAMPOS_COMPARACION:
            return CAMPOS_COMPARACION[columna]
        return columna, TIPOS_CORPUS.get(columna, "texto")

    def diagnostico(self):
        """Muestra las columnas del CSV y cómo se guardará cada una (sin conectar a Mongo)."""
        df = self.cargar_datos()
        print(f"\n== {self.ruta_csv.name}: {len(df):,} filas ==")
        print(f"{'columna CSV':<26} {'campo en Mongo':<34} tipo")
        for col in df.columns:
            campo, tipo = self._destino(col)
            print(f"{col:<26} {campo:<34} {tipo}")

        if "tokens_nltk" in df.columns:
            invalidos = sum(
                1 for v in df["tokens_nltk"] if not _vacio(v) and _literal(v) is None
            )
            print(f"\nFilas con tokens_nltk que no se pudieron interpretar: {invalidos:,}")

    def vaciar(self) -> bool:
        """Borra TODOS los documentos de la colección (pide confirmación). Requiere conectar()."""
        n = self.coleccion.count_documents({})
        resp = input(f"Se borrarán {n} documentos de '{self.coleccion.name}'. Escribe SI para confirmar: ")
        if resp.strip().upper() != "SI":
            print("[!] Cancelado, no se borró nada.")
            return False
        self.coleccion.delete_many({})
        print(f"[✓] Colección vaciada ({n} documentos borrados)")
        return True

    # ---------------- Preparación de documentos ----------------
    @staticmethod
    def _convertir(tipo: str, valor: Any):
        """Convierte un valor del CSV al tipo correcto para Mongo."""
        if _vacio(valor):
            return [] if tipo in _TIPOS_LISTA else None
        return CONVERSORES[tipo](valor)

    def preparar_documentos(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Convierte cada fila en un documento con subdocumentos nltk / spacy / comparacion."""
        destinos = {col: self._destino(col) for col in df.columns}
        documentos = []
        for fila in df.to_dict("records"):
            plano = {
                campo: self._convertir(tipo, fila.get(col))
                for col, (campo, tipo) in destinos.items()
            }
            doc = {"_id": _id_determinista(plano), **_anidar(plano)}
            documentos.append(doc)
        return documentos

    # ---------------- Importación ----------------
    def importar(self, lote: int = 500, limite: Optional[int] = None) -> Dict[str, int]:
        """Importa los documentos con upsert por _id, en lotes. Requiere conectar() antes."""
        if self.coleccion is None:
            raise RuntimeError("Llama a conectar() (o usa 'with') antes de importar.")

        # Documentos que no vienen de este importador (no tienen el campo "nltk")
        ajenos = self.coleccion.count_documents({"nltk": {"$exists": False}})
        if ajenos:
            print(
                f"[!] '{self.coleccion.name}' ya tiene {ajenos:,} documentos de otro importador "
                "(sin el campo 'nltk').\n    Las reseñas pueden quedar repetidas. Para evitarlo "
                "responda NO y ejecute con --vaciar."
            )
            if input("    ¿Continuar de todos modos? Escribe SI para seguir: ").strip().upper() != "SI":
                print("[!] Cancelado, no se importó nada.")
                return {"insertados": 0, "actualizados": 0}

        documentos = self.preparar_documentos(self.cargar_datos(limite))

        # Filas idénticas generan el mismo _id: se deja una sola
        unicos = list({d["_id"]: d for d in documentos}.values())
        if len(unicos) < len(documentos):
            print(f"[!] Filas duplicadas omitidas: {len(documentos) - len(unicos):,}")
        documentos = unicos

        total = {"insertados": 0, "actualizados": 0}
        for i in range(0, len(documentos), lote):
            operaciones = [
                ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in documentos[i : i + lote]
            ]
            res = self.coleccion.bulk_write(operaciones, ordered=False)
            total["insertados"] += res.upserted_count
            total["actualizados"] += res.modified_count
            print(f"[{min(i + lote, len(documentos))}/{len(documentos)}] documentos procesados")

        # Índices para buscar por posición en el CSV, película y tipo de entidad
        self.coleccion.create_index([("indice_csv", ASCENDING)])
        self.coleccion.create_index([("movie_id", ASCENDING)])
        self.coleccion.create_index([("spacy.entidades.tipo", ASCENDING)])
        self.coleccion.create_index([("nltk.entidades.tipo", ASCENDING)])

        print(
            f"[✓] Insertados: {total['insertados']} | actualizados: {total['actualizados']} | "
            f"total en colección: {self.coleccion.count_documents({})}"
        )
        ejemplo = self.coleccion.find_one()
        if ejemplo:
            print(f"[+] Campos de un documento ({len(ejemplo)}):", list(ejemplo.keys()))
        return total


# --------------------------------------------------------------------------
# Línea de comandos
# --------------------------------------------------------------------------
def _recortar(doc: Dict[str, Any], n: int = 5) -> Dict[str, Any]:
    """Recorta las listas largas para que el ejemplo se lea en pantalla."""
    if isinstance(doc, dict):
        return {k: _recortar(v, n) for k, v in doc.items()}
    if isinstance(doc, list) and len(doc) > n:
        return [_recortar(x, n) for x in doc[:n]] + [f"... ({len(doc)} valores)"]
    return doc


def main():
    p = argparse.ArgumentParser(description="Importa la comparación NLTK vs spaCy a MongoDB")
    p.add_argument("--env", default=str(RUTA_ENV), help="ruta del archivo .env")
    p.add_argument("--csv", default=str(CSV_ENTRADA), help="ruta de comparacion_spacy_nltk.csv")
    p.add_argument("--coleccion", default=None,
                   help=f"colección destino (por defecto {COLECCION_POR_DEFECTO})")
    p.add_argument("--lote", type=int, default=500, help="documentos por escritura")
    p.add_argument("--limite", type=int, default=None, help="importar solo las N primeras (pruebas)")
    p.add_argument("--diagnostico", action="store_true",
                   help="muestra las columnas del CSV y cómo se guardará cada una")
    p.add_argument("--vaciar", action="store_true",
                   help="borra los documentos de la colección antes de importar (pide confirmación)")
    p.add_argument("--dry-run", action="store_true",
                   help="no se conecta a Mongo: prepara los datos y muestra un documento")
    args = p.parse_args()

    importador = MongoComparacion(args.env, args.csv, coleccion=args.coleccion)

    if args.diagnostico:
        importador.diagnostico()
        return

    if args.dry_run:
        docs = importador.preparar_documentos(importador.cargar_datos(args.limite or 3))
        print(f"[✓] {len(docs)} documentos preparados. Ejemplo:")
        ejemplo = _recortar(json.loads(json.dumps(docs[0], default=str)))
        print(json.dumps(ejemplo, indent=2, ensure_ascii=False))
        return

    with importador:
        if args.vaciar and not importador.vaciar():
            return
        importador.importar(lote=args.lote, limite=args.limite)


if __name__ == "__main__":
    main()
