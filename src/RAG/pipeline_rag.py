"""Flujo principal de la Capa 1 del sistema RAG sobre reseñas.

Recupera los fragmentos más relevantes de MongoDB Atlas (o del CSV) y usa
un LLM para responder la pregunta del usuario.

Uso:
    python src/RAG/pipeline_rag.py --pregunta "¿Qué opinan de la fotografía?"
    python src/RAG/pipeline_rag.py --estrategia ventanas --top-k 5
    python src/RAG/pipeline_rag.py --fuente csv --comparar
    python src/RAG/pipeline_rag.py --comparar --oraciones-por-ventana 4
    python src/RAG/pipeline_rag.py --estrategia auto --pregunta "¿Qué opinan de la fotografía?"
    python src/RAG/pipeline_rag.py --estrategia fijo --tamano-chunk-fijo 400
"""

from __future__ import annotations

import argparse

try:
    from ..rag_utils import (
        comparar_estrategias,
        crear_mejores_chunks,
        ESTRATEGIA_CHUNKING,
        FUENTE_DATOS,
        MODELO_EMBEDDINGS,
        MODELO_EMBEDDINGS_ALTERNATIVO,
        MODELO_LLM,
        MODELO_LLM_LIGERO,
        ORACIONES_POR_VENTANA,
        PROVEEDOR_LLM,
        SOLAPAMIENTO_CHUNK_FIJO,
        SOLAPAMIENTO_ORACIONES,
        TAMANO_CHUNK_FIJO,
        TOP_K,
        calcular_huella,
        cargar_embeddings,
        crear_indice,
        cargar_indice,
        es_modelo_e5,
        generar_embeddings,
        guardar_embeddings,
        guardar_indice,
        parametros_chunking,
        recuperar_chunks,
    )
    from .fuente_datos import obtener_resenas
    from .generador_llm import construir_contexto, generar_respuesta
except ImportError:  # ejecución directa como script
    import sys
    from pathlib import Path

    _src_dir = str(Path(__file__).resolve().parents[1])
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

    from rag_utils import (
        comparar_estrategias,
        crear_mejores_chunks,
        ESTRATEGIA_CHUNKING,
        FUENTE_DATOS,
        MODELO_EMBEDDINGS,
        MODELO_EMBEDDINGS_ALTERNATIVO,
        MODELO_LLM,
        MODELO_LLM_LIGERO,
        ORACIONES_POR_VENTANA,
        PROVEEDOR_LLM,
        SOLAPAMIENTO_CHUNK_FIJO,
        SOLAPAMIENTO_ORACIONES,
        TAMANO_CHUNK_FIJO,
        TOP_K,
        calcular_huella,
        cargar_embeddings,
        crear_indice,
        cargar_indice,
        es_modelo_e5,
        generar_embeddings,
        guardar_embeddings,
        guardar_indice,
        parametros_chunking,
        recuperar_chunks,
    )
    from fuente_datos import obtener_resenas
    from generador_llm import construir_contexto, generar_respuesta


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
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Ejecuta los diez pasos del pipeline y devuelve la respuesta final."""
    print("\n" + "=" * 60)
    print(f"Pregunta: {pregunta}")
    print(f"Fuente: {fuente} | Chunking: {estrategia} | Top-K: {top_k}")
    print(f"Embeddings: {modelo_embeddings} | LLM: {proveedor} ({modelo_llm})")
    print("Asistente: AvoCineCR (prompt de sistema activo desde el inicio)")
    print("=" * 60)

    # Paso 1: obtención del corpus.
    resenas = obtener_resenas(fuente=fuente, limite=limite)

    # Paso 2: chunking con los metadatos asociados.
    # COMENTARIO: siempre se comparan las dos estrategias y se continúa con la mejor.
    seleccion = crear_mejores_chunks(
        resenas,
        estrategia=estrategia,
        oraciones_por_ventana=oraciones_por_ventana,
        solapamiento=solapamiento,
        tamano_chunk_fijo=tamano_chunk_fijo,
        solapamiento_chunk_fijo=solapamiento_chunk_fijo,
    )
    chunks = seleccion["chunks"]
    estrategia_efectiva = seleccion["estrategia"]
    parametros_efectivos = seleccion["parametros"]
    print(f"[OK] Pipeline continúa con '{estrategia_efectiva}' ({len(chunks)} chunks)")

    parametros = parametros_chunking(
        estrategia_efectiva,
        parametros_efectivos.get("oraciones_por_ventana"),
        parametros_efectivos.get("solapamiento_oraciones"),
        parametros_efectivos.get("tamano_chunk"),
        parametros_efectivos.get("solapamiento_chunk"),
    )
    configuracion = {
        "fuente": fuente,
        "estrategia": estrategia_efectiva,
        "modelo_embeddings": modelo_embeddings,
        "prefijo_e5": es_modelo_e5(modelo_embeddings),
        "oraciones_por_ventana": parametros.get("oraciones_por_ventana"),
        "solapamiento_oraciones": parametros.get("solapamiento_oraciones"),
    }
    if estrategia_efectiva == "fijo":
        configuracion["tamano_chunk_fijo"] = parametros.get("tamano_chunk")
        configuracion["solapamiento_chunk_fijo"] = parametros.get("solapamiento_chunk")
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
    # COMENTARIO: por defecto 'auto' elige la mejor; las otras opciones la fuerzan.
    parser.add_argument(
        "--estrategia",
        choices=["auto", "resena_completa", "ventanas", "fijo"],
        default=ESTRATEGIA_CHUNKING,
        help="auto elige la mejor; las otras opciones la fuerzan",
    )
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Cantidad de chunks a recuperar")
    parser.add_argument("--fuente", choices=["mongo", "csv"], default=FUENTE_DATOS,
                        help="Origen del corpus de reseñas")
    parser.add_argument("--limite", type=int, help="Leer solo las primeras N reseñas (pruebas)")
    parser.add_argument(
        "--oraciones-por-ventana", type=int, default=ORACIONES_POR_VENTANA,
        help="Oraciones por chunk con la estrategia 'ventanas' (3 a 5)",
    )
    parser.add_argument(
        "--solapamiento", type=int, default=SOLAPAMIENTO_ORACIONES,
        help="Oraciones repetidas entre ventanas consecutivas",
    )
    parser.add_argument(
        "--tamano-chunk-fijo", type=int, default=TAMANO_CHUNK_FIJO,
        help="Caracteres por chunk en la estrategia 'fijo'",
    )
    parser.add_argument(
        "--solapamiento-chunk-fijo", type=int, default=SOLAPAMIENTO_CHUNK_FIJO,
        help="Caracteres repetidos entre chunks fijos consecutivos",
    )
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
                        help="Compara las tres estrategias sin usar embeddings ni LLM")
    args = parser.parse_args()

    try:
        if args.comparar:
            resenas = obtener_resenas(fuente=args.fuente, limite=args.limite)
            comparar_estrategias(
                resenas,
                args.oraciones_por_ventana,
                args.solapamiento,
                args.tamano_chunk_fijo,
                args.solapamiento_chunk_fijo,
            )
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
            oraciones_por_ventana=args.oraciones_por_ventana,
            solapamiento=args.solapamiento,
            tamano_chunk_fijo=args.tamano_chunk_fijo,
            solapamiento_chunk_fijo=args.solapamiento_chunk_fijo,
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
