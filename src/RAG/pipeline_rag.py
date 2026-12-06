"""Flujo principal de la Capa 1 del sistema RAG sobre reseñas.

Recupera los fragmentos más relevantes de MongoDB Atlas (o del CSV) y usa
un LLM para responder la pregunta del usuario.

Uso:
    python src/RAG/pipeline_rag.py --pregunta "¿Qué opinan de la fotografía?"
    python src/RAG/pipeline_rag.py --estrategia ventanas --top-k 5
    python src/RAG/pipeline_rag.py --fuente csv --comparar
"""

from __future__ import annotations

import argparse

try:
    from .chunking import comparar_estrategias, crear_chunks
    from .config import (
        ESTRATEGIA_CHUNKING,
        FUENTE_DATOS,
        MODELO_EMBEDDINGS,
        MODELO_EMBEDDINGS_ALTERNATIVO,
        MODELO_LLM,
        MODELO_LLM_LIGERO,
        ORACIONES_POR_VENTANA,
        PROVEEDOR_LLM,
        SOLAPAMIENTO_ORACIONES,
        TOP_K,
    )
    from .embeddings import (
        calcular_huella,
        cargar_embeddings,
        es_modelo_e5,
        generar_embeddings,
        guardar_embeddings,
    )
    from .fuente_datos import obtener_resenas
    from .generador_llm import construir_contexto, generar_respuesta
    from .vector_store import crear_indice, cargar_indice, guardar_indice, recuperar_chunks
except ImportError:  # ejecución directa como script
    from chunking import comparar_estrategias, crear_chunks
    from config import (
        ESTRATEGIA_CHUNKING,
        FUENTE_DATOS,
        MODELO_EMBEDDINGS,
        MODELO_EMBEDDINGS_ALTERNATIVO,
        MODELO_LLM,
        MODELO_LLM_LIGERO,
        ORACIONES_POR_VENTANA,
        PROVEEDOR_LLM,
        SOLAPAMIENTO_ORACIONES,
        TOP_K,
    )
    from embeddings import (
        calcular_huella,
        cargar_embeddings,
        es_modelo_e5,
        generar_embeddings,
        guardar_embeddings,
    )
    from fuente_datos import obtener_resenas
    from generador_llm import construir_contexto, generar_respuesta
    from vector_store import crear_indice, cargar_indice, guardar_indice, recuperar_chunks


def pipeline_rag(
    pregunta,
    top_k=TOP_K,
    estrategia=ESTRATEGIA_CHUNKING,
    fuente=FUENTE_DATOS,
    modelo_embeddings=MODELO_EMBEDDINGS,
    proveedor=PROVEEDOR_LLM,
    modelo_llm=MODELO_LLM,
    limite=None,
    recargar_cache=False,
):
    """Ejecuta los diez pasos del pipeline y devuelve la respuesta final."""
    print("\n" + "=" * 60)
    print(f"Pregunta: {pregunta}")
    print(f"Fuente: {fuente} | Chunking: {estrategia} | Top-K: {top_k}")
    print(f"Embeddings: {modelo_embeddings} | LLM: {proveedor} ({modelo_llm})")
    print("=" * 60)

    # Paso 1: obtención del corpus.
    resenas = obtener_resenas(fuente=fuente, limite=limite)

    # Paso 2: chunking con los metadatos asociados.
    chunks = crear_chunks(
        resenas,
        estrategia=estrategia,
        oraciones_por_ventana=ORACIONES_POR_VENTANA,
        solapamiento=SOLAPAMIENTO_ORACIONES,
    )

    configuracion = {
        "fuente": fuente,
        "estrategia": estrategia,
        "modelo_embeddings": modelo_embeddings,
        "prefijo_e5": es_modelo_e5(modelo_embeddings),
        "oraciones_por_ventana": ORACIONES_POR_VENTANA if estrategia == "ventanas" else None,
        "solapamiento_oraciones": SOLAPAMIENTO_ORACIONES if estrategia == "ventanas" else None,
    }
    huella = calcular_huella(chunks, configuracion)

    # Pasos 3 y 4: embeddings desde caché o generados de nuevo.
    indice = None
    chunks_activos = None
    if not recargar_cache:
        indice, chunks_activos = cargar_indice(configuracion, huella)

    if indice is None:
        vectores = None if recargar_cache else cargar_embeddings(huella, len(chunks))
        if vectores is None:
            vectores = generar_embeddings(chunks, modelo_embeddings)
            guardar_embeddings(vectores, huella)

        # Paso 5: construcción del vector store.
        indice = crear_indice(vectores)
        guardar_indice(indice, chunks, configuracion, huella)
        chunks_activos = chunks

    # Pasos 6 y 7: embedding de la pregunta y recuperación Top-K.
    resultados = recuperar_chunks(pregunta, indice, chunks_activos, modelo_embeddings, top_k)
    print(f"[OK] {len(resultados)} chunks recuperados:")
    for numero, resultado in enumerate(resultados, start=1):
        print(f"    [{numero}] score={resultado['score']:.4f} | {resultado['texto'][:70]}...")

    if not resultados:
        print("[!] No se recuperaron chunks; no se consulta el LLM.")
        return None

    # Pasos 8, 9 y 10: contexto, prompt, generación y retorno.
    contexto = construir_contexto(resultados)
    respuesta = generar_respuesta(pregunta, contexto, proveedor=proveedor, modelo=modelo_llm)
    return respuesta


def main():
    """Lee los argumentos de línea de comandos y muestra la respuesta final."""
    parser = argparse.ArgumentParser(description="Pipeline RAG sobre reseñas de cine")
    parser.add_argument("--pregunta", help="Pregunta del usuario (si falta, se pide por consola)")
    parser.add_argument("--estrategia", choices=["resena_completa", "ventanas"],
                        default=ESTRATEGIA_CHUNKING, help="Estrategia de chunking")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Cantidad de chunks a recuperar")
    parser.add_argument("--fuente", choices=["mongo", "csv"], default=FUENTE_DATOS,
                        help="Origen del corpus de reseñas")
    parser.add_argument("--limite", type=int, help="Leer solo las primeras N reseñas (pruebas)")
    parser.add_argument("--modelo-embeddings", default=MODELO_EMBEDDINGS,
                        help=f"Alternativa: {MODELO_EMBEDDINGS_ALTERNATIVO}")
    parser.add_argument("--proveedor", default=PROVEEDOR_LLM,
                        choices=["ollama", "openai", "claude", "gemini"],
                        help="Proveedor del LLM")
    parser.add_argument("--modelo-llm", default=MODELO_LLM,
                        help=f"Alternativa ligera: {MODELO_LLM_LIGERO}")
    parser.add_argument("--recargar-cache", action="store_true",
                        help="Ignora la caché y vuelve a generar embeddings e índice")
    parser.add_argument("--comparar", action="store_true",
                        help="Compara las dos estrategias de chunking sin usar embeddings ni LLM")
    args = parser.parse_args()

    try:
        if args.comparar:
            resenas = obtener_resenas(fuente=args.fuente, limite=args.limite)
            comparar_estrategias(resenas, ORACIONES_POR_VENTANA, SOLAPAMIENTO_ORACIONES)
            return

        pregunta = args.pregunta or input("Pregunta: ").strip()
        if not pregunta:
            print("[!] No se indicó ninguna pregunta")
            return

        respuesta = pipeline_rag(
            pregunta=pregunta,
            top_k=args.top_k,
            estrategia=args.estrategia,
            fuente=args.fuente,
            modelo_embeddings=args.modelo_embeddings,
            proveedor=args.proveedor,
            modelo_llm=args.modelo_llm,
            limite=args.limite,
            recargar_cache=args.recargar_cache,
        )
    except (ConnectionError, FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"[!] Error: {error}")
        return

    print("\n" + "=" * 60)
    print("RESPUESTA:")
    print(respuesta)
    print("=" * 60)


if __name__ == "__main__":
    main()
