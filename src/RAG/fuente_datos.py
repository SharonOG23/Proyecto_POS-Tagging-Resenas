"""Lectura del corpus de reseñas desde MongoDB Atlas o desde un CSV.

La función pública obtener_resenas() devuelve siempre la misma estructura,
así que el resto del pipeline no necesita saber de dónde vinieron los datos.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from pymongo import MongoClient
from pymongo.errors import PyMongoError

try:
    from .config import (
        ALIAS_CAMPOS,
        COLECCION_POR_DEFECTO,
        DB_POR_DEFECTO,
        FUENTE_DATOS,
        PERMITIR_FALLBACK_CSV,
        RUTA_CERTIFICADOS,
        RUTA_CSV,
        RUTA_ENV,
        load_dotenv,
    )
except ImportError:  # ejecución directa como script
    from config import (
        ALIAS_CAMPOS,
        COLECCION_POR_DEFECTO,
        DB_POR_DEFECTO,
        FUENTE_DATOS,
        PERMITIR_FALLBACK_CSV,
        RUTA_CERTIFICADOS,
        RUTA_CSV,
        RUTA_ENV,
        load_dotenv,
    )

VACIOS = {"", "nan", "none", "null", "desconocido"}
POLARIDADES = {
    "pos": "Positiva",
    "positiva": "Positiva",
    "positive": "Positiva",
    "1": "Positiva",
    "neg": "Negativa",
    "negativa": "Negativa",
    "negative": "Negativa",
    "-1": "Negativa",
    "intermedia": "Intermedia",
    "neutra": "Neutra",
}


def primer_valor(documento, nombres, defecto=""):
    """Devuelve el primer campo presente y no vacío de una lista de alias."""
    for nombre in nombres:
        valor = documento.get(nombre)
        if isinstance(valor, list):
            valor = valor[0] if valor else None
        if valor is None:
            continue
        texto = str(valor).strip()
        if texto.lower() not in VACIOS:
            return texto
    return defecto


def normalizar_polaridad(valor):
    """Convierte POS/NEG o 'positiva'/'negativa' a una etiqueta legible."""
    texto = str(valor).strip()
    if not texto or texto.lower() in VACIOS:
        return "Desconocido"
    return POLARIDADES.get(texto.lower(), texto[0].upper() + texto[1:])


def normalizar_origen(valor):
    """Resume la fuente del texto como 'nativo', 'traducido' u otro valor."""
    texto = str(valor).strip()
    if not texto or texto.lower() in VACIOS:
        return "desconocido"
    texto_minusculas = texto.lower()
    if "filmaffinity" in texto_minusculas:
        return "nativo"
    if "kaggle" in texto_minusculas or "imdb" in texto_minusculas:
        return "traducido"
    return texto


def normalizar_resena(documento):
    """Convierte un documento de Mongo o una fila de CSV en un diccionario uniforme."""
    resena = {campo: primer_valor(documento, nombres) for campo, nombres in ALIAS_CAMPOS.items()}
    resena["calificacion"] = resena["calificacion"] or "Desconocido"
    resena["polaridad"] = normalizar_polaridad(resena["polaridad"])
    resena["origen_texto"] = normalizar_origen(resena["origen_texto"])
    if not resena["id_resena"]:
        resena["id_resena"] = str(documento.get("_id", "sin_id"))
    return resena


def conectar_mongo():
    """Abre la conexión con Atlas, comprueba el clúster y devuelve cliente y colección.

    No imprime la URI para no filtrar el usuario ni la contraseña del .env.
    """
    if not RUTA_ENV.exists():
        raise FileNotFoundError(f"No se encontró el archivo de credenciales: {RUTA_ENV}")

    load_dotenv(RUTA_ENV)
    uri = os.environ.get("MONGO_URI") or os.environ.get("MONGODB_URI") or os.environ.get("ATLAS_URI")
    if not uri:
        raise ValueError(f"Falta la URI de MongoDB en {RUTA_ENV.name}")

    nombre_db = os.environ.get("MONGO_DB", DB_POR_DEFECTO)
    nombre_coleccion = os.environ.get("MONGO_COLLECTION", COLECCION_POR_DEFECTO)

    opciones = {"serverSelectionTimeoutMS": 10000}
    if RUTA_CERTIFICADOS and uri.startswith("mongodb+srv://"):
        opciones["tlsCAFile"] = RUTA_CERTIFICADOS

    cliente = None
    try:
        cliente = MongoClient(uri, **opciones)
        cliente.admin.command("ping")  # MongoClient conecta de forma perezosa.
    except PyMongoError as error:
        if cliente is not None:
            cliente.close()
        pista = ""
        if "TLSV1_ALERT_INTERNAL_ERROR" in str(error) or "SSL handshake failed" in str(error):
            pista = (
                " Revisa que la IP esté autorizada en Atlas (Network Access) "
                "y que las credenciales del .env sean vigentes."
            )
        raise ConnectionError(f"No se pudo conectar a MongoDB: {type(error).__name__}.{pista}") from error

    print(f"[OK] Conectado a {nombre_db}.{nombre_coleccion} en MongoDB Atlas")
    return cliente, cliente[nombre_db][nombre_coleccion]


def obtener_resenas_mongo(limite=None):
    """Obtiene las reseñas de Atlas y las devuelve como lista de diccionarios."""
    cliente, coleccion = conectar_mongo()
    try:
        campos = {nombre: 1 for nombres in ALIAS_CAMPOS.values() for nombre in nombres}
        cursor = coleccion.find({}, campos)
        if limite:
            cursor = cursor.limit(limite)

        resenas = []
        for documento in cursor:
            resena = normalizar_resena(documento)
            if resena["texto"]:
                resenas.append(resena)
    finally:
        cliente.close()

    if not resenas:
        raise ValueError("La colección no devolvió reseñas con texto utilizable")
    print(f"[OK] {len(resenas)} reseñas obtenidas de {coleccion.name}")
    return resenas


def obtener_resenas_csv(ruta_csv=None, limite=None):
    """Lee el CSV de respaldo y devuelve la misma estructura que MongoDB."""
    ruta = Path(ruta_csv) if ruta_csv else RUTA_CSV
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el CSV de respaldo: {ruta}")

    resenas = []
    with ruta.open("r", encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        for numero, fila in enumerate(lector, start=1):
            if limite and numero > limite:
                break
            resena = normalizar_resena(fila)
            if not resena["texto"]:
                continue
            if resena["id_resena"] in {"", "sin_id"}:
                resena["id_resena"] = f"csv-{numero}"
            resenas.append(resena)

    if not resenas:
        raise ValueError(f"El CSV {ruta.name} no contiene reseñas con texto")
    print(f"[OK] {len(resenas)} reseñas obtenidas del CSV {ruta.name}")
    return resenas


def obtener_resenas(fuente=None, limite=None):
    """Elige la fuente del corpus; permite caer al CSV si Atlas falla."""
    origen = (fuente or FUENTE_DATOS).strip().lower()

    if origen == "csv":
        return obtener_resenas_csv(limite=limite)

    if origen == "mongo":
        try:
            return obtener_resenas_mongo(limite=limite)
        except (ConnectionError, ValueError, PyMongoError) as error:
            if not PERMITIR_FALLBACK_CSV:
                raise
            print(f"[!] MongoDB no disponible ({type(error).__name__}). Se usa el CSV de respaldo.")
            return obtener_resenas_csv(limite=limite)

    raise ValueError(f"Fuente desconocida: '{origen}'. Usa 'mongo' o 'csv'")
