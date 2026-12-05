"""
Carga un CSV con columnas:
    indice_csv, texto_es, embeddings.word2vec_avg
a una colección de MongoDB.

Cada documento queda así:
{
    "indice_csv": 0,
    "texto_es": "Difícilmente puedo describir...",
    "embeddings": {
        "word2vec_avg": [0.184731, 0.253717, ...]   # arreglo de 100 floats
    }
}

Requisitos:
    pip install pymongo pandas

Uso:
    python cargar_mongo.py datos.csv
    python cargar_mongo.py datos.csv --uri "mongodb+srv://usuario:clave@cluster.mongodb.net" \
        --db peliculas --coleccion resenas --borrar
"""

import argparse
import json
import sys

import pandas as pd
from pymongo import MongoClient, ASCENDING


def parsear_vector(valor):
    """Convierte el texto '[0.1, 0.2, ...]' en una lista de floats."""
    if pd.isna(valor) or str(valor).strip() == "":
        return None
    return [float(x) for x in json.loads(valor)]


def construir_documentos(ruta_csv):
    df = pd.read_csv(ruta_csv, encoding="utf-8")

    columnas = {"indice_csv", "texto_es", "embeddings.word2vec_avg"}
    faltantes = columnas - set(df.columns)
    if faltantes:
        sys.exit(f"Faltan columnas en el CSV: {faltantes}")

    documentos = []
    for _, fila in df.iterrows():
        documentos.append({
            "indice_csv": int(fila["indice_csv"]),
            "texto_es": str(fila["texto_es"]),
            "embeddings": {
                "word2vec_avg": parsear_vector(fila["embeddings.word2vec_avg"])
            },
        })
    return documentos


def main():
    p = argparse.ArgumentParser(description="Carga CSV con embeddings a MongoDB")
    p.add_argument("csv", help="Ruta del archivo CSV")
    p.add_argument("--uri", default="mongodb://localhost:27017", help="URI de conexión")
    p.add_argument("--db", default="peliculas", help="Base de datos")
    p.add_argument("--coleccion", default="resenas", help="Colección")
    p.add_argument("--lote", type=int, default=1000, help="Documentos por inserción")
    p.add_argument("--borrar", action="store_true", help="Vaciar la colección antes de cargar")
    args = p.parse_args()

    documentos = construir_documentos(args.csv)
    print(f"Leídos {len(documentos)} registros del CSV")

    cliente = MongoClient(args.uri)
    col = cliente[args.db][args.coleccion]

    if args.borrar:
        col.delete_many({})
        print("Colección vaciada")

    # Inserción por lotes
    for i in range(0, len(documentos), args.lote):
        col.insert_many(documentos[i:i + args.lote], ordered=False)
        print(f"  Insertados {min(i + args.lote, len(documentos))}/{len(documentos)}")

    # Índice único para no duplicar registros si se vuelve a cargar
    col.create_index([("indice_csv", ASCENDING)], unique=True)

    print(f"Listo: {col.count_documents({})} documentos en {args.db}.{args.coleccion}")
    cliente.close()


if __name__ == "__main__":
    main()
