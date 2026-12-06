"""Sube los resultados de BETO a MongoDB Atlas.

Carga tres archivos CSV de data/results/beto/ en la colección BETO de la base
de datos movies_db:
    - busqueda_resenas.csv
    - mlm_predicciones.csv
    - resenas_indice.csv

Cada documento lleva el campo "archivo_origen" para saber de qué CSV viene,
ya que los tres comparten la misma colección.

Antes de ejecutar:
    python -m pip install pymongo pandas

La cadena de conexión se lee del archivo atlas-credentials.env, que se busca
en la carpeta del proyecto y en las carpetas superiores. También se acepta la
variable de entorno MONGODB_URI si ya está definida.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pymongo import MongoClient
from pymongo.errors import PyMongoError

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

DIR_PROYECTO = Path(__file__).resolve().parent.parent
DIR_BETO = DIR_PROYECTO / "data" / "results" / "beto"
NOMBRE_ARCHIVO_ENV = "atlas-credentials.env"

ARCHIVOS = [
    "busqueda_resenas.csv",
    "mlm_predicciones.csv",
    "resenas_indice.csv",
]

NOMBRE_BD = "movies_db"
NOMBRE_COLECCION = "BETO"

# Si es True, borra los documentos anteriores de cada archivo antes de subirlo,
# para no duplicar datos al ejecutar el script varias veces.
REEMPLAZAR_EXISTENTES = True

TAMANO_LOTE = 1000


# ---------------------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------------------

def _configurar_consola():
    """Fuerza UTF-8 para que los acentos se vean bien en Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def buscar_archivo_env():
    """Busca atlas-credentials.env en src/, en el proyecto y en carpetas superiores."""
    carpetas = [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    for carpeta in carpetas:
        ruta = carpeta / NOMBRE_ARCHIVO_ENV
        if ruta.exists():
            return ruta
    return None


def leer_archivo_env(ruta):
    """Lee un archivo .env sencillo (CLAVE=valor) y devuelve un diccionario."""
    valores = {}
    for linea in ruta.read_text(encoding="utf-8-sig").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, valor = linea.split("=", 1)
        clave = clave.strip()
        if clave.lower().startswith("export "):
            clave = clave[7:].strip()
        valores[clave] = valor.strip().strip('"').strip("'")
    return valores


def obtener_uri():
    """Obtiene la cadena de conexión del entorno o de atlas-credentials.env."""
    uri = os.environ.get("MONGODB_URI")
    if uri:
        return uri

    ruta_env = buscar_archivo_env()
    if ruta_env is None:
        sys.exit(
            f"No se encontró {NOMBRE_ARCHIVO_ENV}. Colócalo en la carpeta del "
            f"proyecto ({DIR_PROYECTO})."
        )

    print(f"Leyendo credenciales de {ruta_env}")
    valores = leer_archivo_env(ruta_env)

    # Se usa la primera variable cuyo valor sea una cadena de conexión de MongoDB,
    # sin importar cómo se llame (MONGODB_URI, MONGO_URI, ATLAS_URI, etc.).
    for valor in valores.values():
        if valor.startswith(("mongodb://", "mongodb+srv://")):
            return valor

    claves = ", ".join(valores) or "(ninguna)"
    sys.exit(
        f"{ruta_env.name} no tiene ninguna cadena que empiece por "
        f"'mongodb+srv://' o 'mongodb://'.\nVariables encontradas: {claves}"
    )


def conectar():
    """Crea la conexión con MongoDB Atlas."""
    uri = obtener_uri()

    cliente = MongoClient(uri, serverSelectionTimeoutMS=10000)
    cliente.admin.command("ping")
    print("Conexión con MongoDB Atlas correcta.\n")
    return cliente


def leer_csv(ruta):
    """Lee un CSV y lo convierte en una lista de diccionarios para MongoDB."""
    df = pd.read_csv(ruta, encoding="utf-8")
    # MongoDB no acepta NaN como valor vacío; se cambia por None (null).
    df = df.astype(object).where(pd.notna(df), None)

    fecha_carga = datetime.now(timezone.utc)
    documentos = df.to_dict(orient="records")
    for documento in documentos:
        documento["archivo_origen"] = ruta.stem
        documento["fecha_carga"] = fecha_carga
    return documentos


def subir_archivo(coleccion, ruta):
    """Sube un CSV a la colección y devuelve cuántos documentos insertó."""
    if not ruta.exists():
        print(f"  [Omitido] No se encontró {ruta}")
        return 0

    documentos = leer_csv(ruta)
    if not documentos:
        print(f"  [Omitido] {ruta.name} está vacío.")
        return 0

    if REEMPLAZAR_EXISTENTES:
        borrados = coleccion.delete_many({"archivo_origen": ruta.stem}).deleted_count
        if borrados:
            print(f"  Se borraron {borrados:,} documentos anteriores de {ruta.name}")

    insertados = 0
    for inicio in range(0, len(documentos), TAMANO_LOTE):
        lote = documentos[inicio : inicio + TAMANO_LOTE]
        resultado = coleccion.insert_many(lote)
        insertados += len(resultado.inserted_ids)

    print(f"  {ruta.name}: {insertados:,} documentos insertados")
    return insertados


def main():
    _configurar_consola()
    print(f"Carpeta de origen: {DIR_BETO}")
    print(f"Destino: {NOMBRE_BD}.{NOMBRE_COLECCION}\n")

    try:
        cliente = conectar()
    except PyMongoError as error:
        sys.exit(f"No se pudo conectar con MongoDB Atlas: {error}")

    try:
        coleccion = cliente[NOMBRE_BD][NOMBRE_COLECCION]
        total = 0
        for nombre in ARCHIVOS:
            total += subir_archivo(coleccion, DIR_BETO / nombre)

        coleccion.create_index("archivo_origen")

        print(f"\nTotal insertado: {total:,} documentos")
        print("Documentos en la colección por archivo:")
        for nombre in ARCHIVOS:
            origen = Path(nombre).stem
            cantidad = coleccion.count_documents({"archivo_origen": origen})
            print(f"  {origen}: {cantidad:,}")
    except PyMongoError as error:
        sys.exit(f"Error al subir los datos: {error}")
    finally:
        cliente.close()


if __name__ == "__main__":
    main()