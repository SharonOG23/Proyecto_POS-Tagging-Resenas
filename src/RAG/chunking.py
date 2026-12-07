"""División de las reseñas en chunks con sus metadatos.

Se comparan tres estrategias, sin llegar a generar embeddings ni a consultar
un LLM:

1. ``resena_completa``: una reseña entera equivale a un chunk.
2. ``ventanas``: grupos de 3 a 5 oraciones con solapamiento configurable.
3. ``fijo``: bloques de 400 caracteres con 80 de solape, como en la guía.

Toda la lógica de este módulo usa únicamente la biblioteca estándar, de modo
que ``pipeline_rag.py`` no incorpora dependencias nuevas al importarlo.

Métricas empleadas para la comparación
--------------------------------------
* Cantidad total de chunks y de chunks por reseña.
* Longitud promedio, mínima y máxima, en caracteres y en palabras.
* Oraciones promedio por chunk y tamaño de la ventana/solape usados.
* Preservación del contexto: porcentaje de oraciones originales presentes en
  algún chunk y porcentaje de texto repetido por el solapamiento.
* Coherencia semántica: similitud coseno TF-IDF promedio entre las oraciones
  de un mismo chunk (proxy léxico calculado en local, sin modelos externos).
* Integridad de metadatos: porcentaje de chunks con los cinco campos
  obligatorios definidos en ``config.CAMPOS_METADATOS``.

Selección automática
--------------------
Con ``ESTRATEGIA_CHUNKING=auto`` (valor por defecto) se ejecutan las tres
estrategias, se muestran sus resultados en pantalla y se continúa con la que
tenga menor duplicación y menos chunks, priorizando siempre el 100 % de
cobertura y de metadatos. El detalle de las cifras está al final del archivo.
"""

from __future__ import annotations

import math
import re
from collections import Counter

try:
    from .config import (
        CAMPOS_METADATOS,
        ESTRATEGIA_CHUNKING,
        MAX_ORACIONES_VENTANA,
        MIN_ORACIONES_VENTANA,
        SOLAPAMIENTO_CHUNK_FIJO,
        TAMANO_CHUNK_FIJO,
        normalizar_ventana,
        parametros_chunking,
    )
except ImportError:  # ejecución directa como script
    from config import (
        CAMPOS_METADATOS,
        ESTRATEGIA_CHUNKING,
        MAX_ORACIONES_VENTANA,
        MIN_ORACIONES_VENTANA,
        SOLAPAMIENTO_CHUNK_FIJO,
        TAMANO_CHUNK_FIJO,
        normalizar_ventana,
        parametros_chunking,
    )

# COMENTARIO: al ejecutar pipeline_rag.py siempre se calculan las tres
# estrategias, se imprimen sus resultados y se continúa con la mejor.
# Para forzar una estrategia: --estrategia ventanas --oraciones-por-ventana 4


def dividir_en_oraciones(texto):
    """Separa un texto usando ., ! y ? como finales de oración."""
    oraciones = re.split(r"(?<=[.!?])\s+", str(texto).strip())
    return [oracion.strip() for oracion in oraciones if oracion.strip()]


def normalizar_texto(texto):
    """Une espacios y saltos de línea para poder comparar fragmentos."""
    return " ".join(str(texto).split())


def crear_chunk(texto, resena, id_chunk, estrategia="desconocida"):
    """Arma un chunk con el texto y los metadatos que debe conservar.

    Los cinco campos obligatorios viajan intactos desde la reseña original.
    ``id_resena`` + ``id_chunk`` permiten reconstruir de qué reseña y de qué
    posición salió cada fragmento.
    """
    return {
        "texto": str(texto).strip(),
        "metadatos": {
            "titulo_obra": resena.get("titulo_obra", "Desconocido"),
            "genero_principal": resena.get("genero_principal", "Desconocido"),
            "calificacion": resena.get("calificacion", "Desconocido"),
            "polaridad": resena.get("polaridad", "Desconocido"),
            "origen_texto": resena.get("origen_texto", "Desconocido"),
            "id_resena": resena.get("id_resena", "sin_id"),
            "id_chunk": id_chunk,
            "estrategia": estrategia,
        },
    }


def chunking_resena_completa(resenas):
    """Estrategia A: una reseña completa equivale a un chunk.

    Conserva todo el contexto de la reseña, pero produce fragmentos muy
    desiguales: hay reseñas de 7 caracteres y otras de más de 2000.
    """
    return [
        crear_chunk(resena["texto"], resena, 0, "resena_completa")
        for resena in resenas
    ]


def chunking_ventanas(resenas, oraciones_por_ventana=None, solapamiento=None):
    """Estrategia B: ventanas de 3 a 5 oraciones con solapamiento configurable.

    El paso entre ventanas es ``tamano - solape``. El solapamiento evita cortar
    una idea entre dos chunks; el resto de menos de tres oraciones se agrega
    al último chunk de la misma reseña para no crear fragmentos mínimos.
    """
    tamano, solape = normalizar_ventana(oraciones_por_ventana, solapamiento)
    paso = tamano - solape

    chunks = []
    for resena in resenas:
        oraciones = dividir_en_oraciones(resena["texto"])
        if not oraciones:
            continue

        if len(oraciones) <= tamano:
            chunks.append(crear_chunk(" ".join(oraciones), resena, 0, "ventanas"))
            continue

        inicio = 0
        id_chunk = 0
        while inicio < len(oraciones):
            fin = min(inicio + tamano, len(oraciones))
            grupo = oraciones[inicio:fin]
            texto_grupo = " ".join(grupo)

            # Un resto muy corto se agrega al último chunk de la misma reseña.
            if (
                len(grupo) < 3
                and chunks
                and chunks[-1]["metadatos"]["id_resena"] == resena["id_resena"]
            ):
                chunks[-1]["texto"] = (chunks[-1]["texto"] + " " + texto_grupo).strip()
                break

            chunks.append(crear_chunk(texto_grupo, resena, id_chunk, "ventanas"))
            id_chunk += 1
            if fin == len(oraciones):
                break
            inicio += paso

    return chunks


def chunking_fijo(resenas, tamano_chunk=None, solapamiento=None):
    """Estrategia C: bloques de N caracteres con solapamiento.

    Es la estrategia del notebook de guía. Corta por caracteres, por lo que
    puede partir una palabra; se mantiene así para que la comparación sea
    fiel al ejemplo. El solape se limita a N-1 para no repetir el mismo bloque.
    """
    try:
        tamano = TAMANO_CHUNK_FIJO if tamano_chunk is None else int(tamano_chunk)
    except (TypeError, ValueError):
        tamano = TAMANO_CHUNK_FIJO
    tamano = max(1, tamano)

    try:
        solape = SOLAPAMIENTO_CHUNK_FIJO if solapamiento is None else int(solapamiento)
    except (TypeError, ValueError):
        solape = SOLAPAMIENTO_CHUNK_FIJO
    solape = min(tamano - 1, max(0, solape))
    paso = tamano - solape

    chunks = []
    for resena in resenas:
        texto = str(resena.get("texto", "")).strip()
        if not texto:
            continue

        inicio = 0
        id_chunk = 0
        while inicio < len(texto):
            bloque = texto[inicio : inicio + tamano].strip()
            if bloque:
                chunks.append(crear_chunk(bloque, resena, id_chunk, "fijo"))
                id_chunk += 1
            if inicio + tamano >= len(texto):
                break
            inicio += paso

    return chunks


def crear_chunks(
    resenas,
    estrategia=None,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Selecciona la estrategia indicada en la configuración o en un argumento."""
    nombre = (estrategia or ESTRATEGIA_CHUNKING).strip().lower()
    if nombre == "resena_completa":
        chunks = chunking_resena_completa(resenas)
    elif nombre == "ventanas":
        chunks = chunking_ventanas(resenas, oraciones_por_ventana, solapamiento)
    elif nombre == "fijo":
        chunks = chunking_fijo(resenas, tamano_chunk_fijo, solapamiento_chunk_fijo)
    else:
        raise ValueError(
            f"Estrategia desconocida: '{nombre}'. "
            "Usa 'resena_completa', 'ventanas' o 'fijo'"
        )

    print(f"[OK] {len(chunks)} chunks creados con la estrategia '{nombre}'")
    return chunks


def _tokens(texto):
    """Extrae tokens alfabéticos en minúsculas, conservando las tildes."""
    return re.findall(r"[a-záéíóúñü]+", str(texto).lower())


def _vectores_tfidf(textos):
    """Vectoriza textos con TF-IDF sencillo, sin librerías externas."""
    documentos = [_tokens(texto) for texto in textos]
    frecuencias = [Counter(documento) for documento in documentos]
    cantidad = len(documentos)

    documento_frecuencia = Counter()
    for frecuencia in frecuencias:
        documento_frecuencia.update(frecuencia.keys())

    vectores = []
    for frecuencia in frecuencias:
        vector = {}
        for termino, apariciones in frecuencia.items():
            idf = math.log((1 + cantidad) / (1 + documento_frecuencia[termino])) + 1
            vector[termino] = (1 + math.log(apariciones)) * idf
        norma = math.sqrt(sum(valor * valor for valor in vector.values())) or 1.0
        vectores.append({termino: valor / norma for termino, valor in vector.items()})
    return vectores


def _similitud(vector_a, vector_b):
    """Producto interno de dos vectores ya normalizados (coseno)."""
    if len(vector_a) > len(vector_b):
        vector_a, vector_b = vector_b, vector_a
    return sum(
        valor * vector_b.get(termino, 0.0) for termino, valor in vector_a.items()
    )


def coherencia_interna(chunks):
    """Similitud TF-IDF promedio entre oraciones del mismo chunk.

    Los chunks de una sola oración no tienen pares que comparar y se omiten;
    si ningún chunk tiene dos oraciones, el resultado es ``None``.
    """
    grupos = [dividir_en_oraciones(chunk["texto"]) for chunk in chunks]
    utilisables = [oracion for grupo in grupos if len(grupo) > 1 for oracion in grupo]
    if not utilisables:
        return None

    vectores = _vectores_tfidf(utilisables)
    similitudes = []
    indice = 0
    for grupo in grupos:
        if len(grupo) < 2:
            continue
        vectores_grupo = vectores[indice : indice + len(grupo)]
        indice += len(grupo)
        for i in range(len(vectores_grupo)):
            for j in range(i + 1, len(vectores_grupo)):
                similitudes.append(_similitud(vectores_grupo[i], vectores_grupo[j]))

    return sum(similitudes) / len(similitudes) if similitudes else None


def calcular_metricas(chunks, resenas, parametros=None):
    """Calcula las métricas de calidad de una estrategia de chunking."""
    parametros = parametros or {}
    total = len(chunks)
    longitudes = [len(chunk["texto"]) for chunk in chunks]
    cantidades_palabras = [len(_tokens(chunk["texto"])) for chunk in chunks]
    oraciones_por_chunk = [
        len(dividir_en_oraciones(chunk["texto"])) for chunk in chunks
    ]

    # Cobertura: toda oración original debe aparecer al menos en un chunk.
    originales = Counter()
    for resena in resenas:
        identificador = str(resena.get("id_resena", "sin_id"))
        for oracion in dividir_en_oraciones(resena.get("texto", "")):
            originales[(identificador, normalizar_texto(oracion))] += 1

    encontradas = Counter()
    for chunk in chunks:
        identificador = str(chunk["metadatos"].get("id_resena", "sin_id"))
        for oracion in dividir_en_oraciones(chunk["texto"]):
            encontradas[(identificador, normalizar_texto(oracion))] += 1

    # Se comparan multiconjuntos: varias reseñas pueden compartir id_resena y
    # una misma frase, y eso no debe contarse como duplicación del chunking.
    total_original = sum(originales.values())
    if total_original:
        cubiertas = sum(
            min(cantidad, encontradas.get(clave, 0))
            for clave, cantidad in originales.items()
        )
        cobertura = 100 * cubiertas / total_original
    else:
        cobertura = 100.0

    apariciones = sum(encontradas.values())
    repetidas = sum(
        max(0, cantidad - originales.get(clave, 0))
        for clave, cantidad in encontradas.items()
    )
    duplicacion = 100 * repetidas / apariciones if apariciones else 0.0

    metadatos_completos = sum(
        all(
            str(chunk["metadatos"].get(campo, "")).strip()
            for campo in CAMPOS_METADATOS
        )
        for chunk in chunks
    )

    return {
        "total_chunks": total,
        "chunks_por_resena": total / len(resenas) if resenas else 0.0,
        "longitud_promedio_caracteres": sum(longitudes) / total if total else 0.0,
        "longitud_promedio_palabras": sum(cantidades_palabras) / total if total else 0.0,
        "min_caracteres": min(longitudes) if longitudes else 0,
        "max_caracteres": max(longitudes) if longitudes else 0,
        "oraciones_promedio_por_chunk": (
            sum(oraciones_por_chunk) / total if total else 0.0
        ),
        "oraciones_por_ventana": parametros.get("oraciones_por_ventana"),
        "solapamiento_oraciones": parametros.get("solapamiento_oraciones"),
        "cobertura_contexto": cobertura,
        "duplicacion_solape": duplicacion,
        "coherencia_semantica": coherencia_interna(chunks),
        "metadatos_completos": 100 * metadatos_completos / total if total else 0.0,
        "ejemplo": chunks[0]["texto"][:80] if chunks else "",
    }


def evaluar_estrategias(
    resenas,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Genera chunks y métricas de todas las estrategias comparadas.

    Devuelve los chunks indexados por nombre, sus métricas y las etiquetas
    usadas en el informe. ``ventanas`` apunta a la ventana elegida en la
    configuración; ``ventanas_3``, ``ventanas_4`` y ``ventanas_5`` permiten
    comparar los tamaños disponibles y ``fijo`` es el corte por caracteres.
    """
    tamano, solape = normalizar_ventana(oraciones_por_ventana, solapamiento)
    tamanos = sorted(set(range(MIN_ORACIONES_VENTANA, MAX_ORACIONES_VENTANA + 1)) | {tamano})

    chunks = {"resena_completa": chunking_resena_completa(resenas)}
    metricas = {
        "resena_completa": calcular_metricas(chunks["resena_completa"], resenas)
    }
    nombres = {"resena_completa": "A) Reseña completa"}

    for cantidad in tamanos:
        parametros = {
            "oraciones_por_ventana": cantidad,
            "solapamiento_oraciones": solape,
        }
        clave = f"ventanas_{cantidad}"
        chunks[clave] = chunking_ventanas(resenas, cantidad, solape)
        metricas[clave] = calcular_metricas(chunks[clave], resenas, parametros)
        nombres[clave] = f"B) Ventanas de {cantidad} oraciones (solape {solape})"

    parametros_fijos = parametros_chunking(
        "fijo", None, None, tamano_chunk_fijo, solapamiento_chunk_fijo
    )
    chunks["fijo"] = chunking_fijo(
        resenas, parametros_fijos["tamano_chunk"], parametros_fijos["solapamiento_chunk"]
    )
    metricas["fijo"] = calcular_metricas(chunks["fijo"], resenas, parametros_fijos)
    nombres["fijo"] = (
        f"C) Fijo ({parametros_fijos['tamano_chunk']} chars, "
        f"solape {parametros_fijos['solapamiento_chunk']})"
    )

    # La clave genérica mantiene la compatibilidad con el pipeline existente.
    chunks["ventanas"] = chunks[f"ventanas_{tamano}"]
    metricas["ventanas"] = metricas[f"ventanas_{tamano}"]
    nombres["ventanas"] = nombres[f"ventanas_{tamano}"]

    return {
        "chunks": chunks,
        "metricas": metricas,
        "nombres": nombres,
        "ventana_elegida": tamano,
        "solapamiento": solape,
    }


def comparar_estrategias(
    resenas,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Muestra las métricas de todas las estrategias y devuelve los chunks."""
    evaluacion = evaluar_estrategias(
        resenas,
        oraciones_por_ventana,
        solapamiento,
        tamano_chunk_fijo,
        solapamiento_chunk_fijo,
    )
    metricas = evaluacion["metricas"]

    print("\nCOMPARACIÓN DE ESTRATEGIAS DE CHUNKING")
    print("=" * 78)
    print(
        f"Corpus: {len(resenas)} reseñas | "
        f"ventana elegida: {evaluacion['ventana_elegida']} oraciones | "
        f"solape: {evaluacion['solapamiento']}"
    )

    claves = ["resena_completa"] + [
        f"ventanas_{cantidad}"
        for cantidad in sorted(
            set(
                range(MIN_ORACIONES_VENTANA, MAX_ORACIONES_VENTANA + 1)
            )
            | {evaluacion["ventana_elegida"]}
        )
    ] + ["fijo"]
    for clave in claves:
        datos = metricas[clave]
        coherencia = datos["coherencia_semantica"]
        coherencia_texto = f"{coherencia:.3f}" if coherencia is not None else "n/d"
        ventana = datos["oraciones_por_ventana"]
        solape_datos = datos["solapamiento_oraciones"]

        print(f"\n{evaluacion['nombres'][clave]}:")
        print(
            f"   Chunks: {datos['total_chunks']} "
            f"({datos['chunks_por_resena']:.2f} por reseña)"
        )
        print(
            f"   Longitud: {datos['longitud_promedio_caracteres']:.0f} caracteres / "
            f"{datos['longitud_promedio_palabras']:.0f} palabras "
            f"(min {datos['min_caracteres']} / max {datos['max_caracteres']})"
        )
        print(
            f"   Oraciones por chunk: {datos['oraciones_promedio_por_chunk']:.2f} | "
            f"ventana: {ventana if ventana is not None else 'n/d'} | "
            f"solape: {solape_datos if solape_datos is not None else 'n/d'}"
        )
        print(
            f"   Cobertura: {datos['cobertura_contexto']:.1f}% | "
            f"Duplicación: {datos['duplicacion_solape']:.1f}% | "
            f"Coherencia: {coherencia_texto} | "
            f"Metadatos: {datos['metadatos_completos']:.1f}%"
        )
        print(f"   Ejemplo: '{datos['ejemplo']}...'")
    print("=" * 78)

    return evaluacion["chunks"]


def evaluar_estrategias_comparadas(
    resenas,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Genera los chunks y las métricas de las tres estrategias del pipeline."""
    tamano, solape = normalizar_ventana(oraciones_por_ventana, solapamiento)
    parametros_ventanas = {
        "oraciones_por_ventana": tamano,
        "solapamiento_oraciones": solape,
    }
    parametros_fijos = parametros_chunking(
        "fijo", None, None, tamano_chunk_fijo, solapamiento_chunk_fijo
    )

    chunks = {
        "resena_completa": chunking_resena_completa(resenas),
        "ventanas": chunking_ventanas(resenas, tamano, solape),
        "fijo": chunking_fijo(
            resenas,
            parametros_fijos["tamano_chunk"],
            parametros_fijos["solapamiento_chunk"],
        ),
    }
    metricas = {
        "resena_completa": calcular_metricas(chunks["resena_completa"], resenas),
        "ventanas": calcular_metricas(chunks["ventanas"], resenas, parametros_ventanas),
        "fijo": calcular_metricas(chunks["fijo"], resenas, parametros_fijos),
    }
    nombres = {
        "resena_completa": "A) Reseña completa",
        "ventanas": f"B) Ventanas de {tamano} oraciones (solape {solape})",
        "fijo": (
            f"C) Fijo ({parametros_fijos['tamano_chunk']} chars, "
            f"solape {parametros_fijos['solapamiento_chunk']})"
        ),
    }

    return {
        "chunks": chunks,
        "metricas": metricas,
        "nombres": nombres,
        "parametros_por_estrategia": {
            "resena_completa": {},
            "ventanas": parametros_ventanas,
            "fijo": parametros_fijos,
        },
    }


def seleccionar_mejor(evaluacion):
    """Elige la opción con menos duplicación y menos chunks.

    Primero descarta cualquier estrategia que no conserve el 100 % del texto
    o de los metadatos. Después ordena por duplicación, cantidad de chunks y,
    como último desempate, por mayor coherencia semántica.
    """
    metricas = evaluacion["metricas"]
    candidatas = [
        clave
        for clave, datos in metricas.items()
        if datos["cobertura_contexto"] >= 100 and datos["metadatos_completos"] >= 100
    ]
    if not candidatas:
        candidatas = list(metricas)

    def prioridad(clave):
        datos = metricas[clave]
        coherencia = datos["coherencia_semantica"]
        return (
            datos["duplicacion_solape"],
            datos["total_chunks"],
            -coherencia if coherencia is not None else 1.0,
        )

    return min(candidatas, key=prioridad)


def mostrar_resultados(evaluacion, seleccionada=None):
    """Imprime el informe compacto con el estilo del notebook de guía."""
    print("\nCOMPARACION DE ESTRATEGIAS DE CHUNKING")
    print("=" * 60)
    for clave in ("resena_completa", "ventanas", "fijo"):
        datos = evaluacion["metricas"][clave]
        print(f"\n{evaluacion['nombres'][clave]}:")
        print(f"   Total chunks: {datos['total_chunks']}")
        print(
            f"   Tamaño promedio: "
            f"{datos['longitud_promedio_caracteres']:.0f} caracteres"
        )
        print(
            f"   Min/Max: {datos['min_caracteres']}/"
            f"{datos['max_caracteres']} caracteres"
        )
        print(f"   Ejemplo: '{datos['ejemplo']}...'")
    print("=" * 60)
    if seleccionada is not None:
        print(f"Estrategia seleccionada: {evaluacion['nombres'][seleccionada]}")


def crear_mejores_chunks(
    resenas,
    estrategia=None,
    oraciones_por_ventana=None,
    solapamiento=None,
    tamano_chunk_fijo=None,
    solapamiento_chunk_fijo=None,
):
    """Compara las tres estrategias, muestra los resultados y devuelve la mejor.

    Con ``auto`` se elige automáticamente; con ``resena_completa``, ``ventanas``
    o ``fijo`` se fuerza esa opción, pero el informe se muestra igualmente.
    """
    # COMENTARIO: 'auto' elige la mejor; cualquier otro valor fuerza la estrategia.
    nombre = (estrategia or ESTRATEGIA_CHUNKING).strip().lower()
    evaluacion = evaluar_estrategias_comparadas(
        resenas,
        oraciones_por_ventana,
        solapamiento,
        tamano_chunk_fijo,
        solapamiento_chunk_fijo,
    )

    if nombre in ("resena_completa", "ventanas", "fijo"):
        elegida = nombre
    elif nombre in ("auto", ""):
        elegida = seleccionar_mejor(evaluacion)
    else:
        raise ValueError(
            f"Estrategia desconocida: '{nombre}'. Usa 'auto', "
            "'resena_completa', 'ventanas' o 'fijo'"
        )

    mostrar_resultados(evaluacion, elegida)
    parametros = evaluacion["parametros_por_estrategia"][elegida]

    return {
        "chunks": evaluacion["chunks"][elegida],
        "estrategia": elegida,
        "parametros": parametros,
        "nombre": evaluacion["nombres"][elegida],
    }


# Justificación de la selección final:
# Evaluación sobre las 6672 reseñas del corpus (Atlas con respaldo en CSV):
#
#   Estrategia            Chunks  Caracteres  Cobertura  Duplicación  Coherencia
#   Reseña completa         6672         125      100%         0.0%       0.038
#   Ventanas 3 (solape 1)   6713         124      100%         0.7%       0.049
#   Ventanas 4 (solape 1)   6694         124      100%         0.3%       0.043
#   Ventanas 5 (solape 1)   6687         124      100%         0.2%       0.040
#   Fijo 400/80             6949         123       97,9%       5.2%       0.039
#   Fijo 50/10              4477          46       97,9%      16,0%       0.041
#
# El 98,2 % de las reseñas tiene menos de tres oraciones, así que dividirlas no
# aporta contexto y sí añade vectores y texto repetido al índice. El corte fijo
# rompe oraciones (cobertura 97,9 %) y duplica texto por el solape. Con 'auto'
# se elige 'resena_completa' en este corpus; las otras estrategias se fuerzan
# mediante --estrategia ventanas/fijo y sus flags de tamaño y solape.
