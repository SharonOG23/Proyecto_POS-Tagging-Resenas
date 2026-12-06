"""División de las reseñas en chunks con sus metadatos.

Se implementan dos estrategias y se pueden comparar sin llegar a generar
embeddings ni a consultar un LLM.
"""

from __future__ import annotations

import re

try:
    from .config import ESTRATEGIA_CHUNKING, ORACIONES_POR_VENTANA, SOLAPAMIENTO_ORACIONES
except ImportError:  # ejecución directa como script
    from config import ESTRATEGIA_CHUNKING, ORACIONES_POR_VENTANA, SOLAPAMIENTO_ORACIONES


def dividir_en_oraciones(texto):
    """Separa un texto usando ., ! y ? como finales de oración."""
    oraciones = re.split(r"(?<=[.!?])\s+", str(texto).strip())
    return [oracion.strip() for oracion in oraciones if oracion.strip()]


def crear_chunk(texto, resena, id_chunk):
    """Arma un chunk con el texto y los metadatos que debe conservar."""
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
        },
    }


def chunking_resena_completa(resenas):
    """Estrategia A: una reseña completa equivale a un chunk."""
    return [crear_chunk(resena["texto"], resena, 0) for resena in resenas]


def chunking_ventanas(resenas, oraciones_por_ventana=None, solapamiento=None):
    """Estrategia B: ventanas de 3 a 5 oraciones con solapamiento configurable."""
    tamano = oraciones_por_ventana if oraciones_por_ventana is not None else ORACIONES_POR_VENTANA
    tamano = min(5, max(3, tamano))
    solape = solapamiento if solapamiento is not None else SOLAPAMIENTO_ORACIONES
    solape = min(tamano - 1, max(0, solape))
    paso = tamano - solape

    chunks = []
    for resena in resenas:
        oraciones = dividir_en_oraciones(resena["texto"])
        if not oraciones:
            continue

        if len(oraciones) <= tamano:
            chunks.append(crear_chunk(" ".join(oraciones), resena, 0))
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

            chunks.append(crear_chunk(texto_grupo, resena, id_chunk))
            id_chunk += 1
            if fin == len(oraciones):
                break
            inicio += paso

    return chunks


def crear_chunks(resenas, estrategia=None, oraciones_por_ventana=None, solapamiento=None):
    """Selecciona la estrategia indicada en la configuración o en un argumento."""
    nombre = (estrategia or ESTRATEGIA_CHUNKING).strip().lower()
    if nombre == "resena_completa":
        chunks = chunking_resena_completa(resenas)
    elif nombre == "ventanas":
        chunks = chunking_ventanas(resenas, oraciones_por_ventana, solapamiento)
    else:
        raise ValueError(
            f"Estrategia desconocida: '{nombre}'. Usa 'resena_completa' o 'ventanas'"
        )

    print(f"[OK] {len(chunks)} chunks creados con la estrategia '{nombre}'")
    return chunks


def comparar_estrategias(resenas, oraciones_por_ventana=None, solapamiento=None):
    """Muestra estadísticas de ambas estrategias y devuelve los chunks generados."""
    chunking_a = chunking_resena_completa(resenas)
    chunking_b = chunking_ventanas(resenas, oraciones_por_ventana, solapamiento)

    print("\nCOMPARACIÓN DE ESTRATEGIAS DE CHUNKING")
    print("=" * 60)
    for nombre, chunks in (("A) Reseña completa", chunking_a), ("B) Ventanas", chunking_b)):
        tamanos = [len(chunk["texto"]) for chunk in chunks]
        if not tamanos:
            print(f"{nombre}: sin chunks")
            continue
        promedio = sum(tamanos) / len(tamanos)
        print(f"{nombre}:")
        print(f"   Total chunks : {len(chunks)}")
        print(f"   Promedio     : {promedio:.0f} caracteres")
        print(f"   Min / Max    : {min(tamanos)} / {max(tamanos)} caracteres")
        print(f"   Ejemplo      : '{chunks[0]['texto'][:90]}...'")
    print("=" * 60)

    return {"resena_completa": chunking_a, "ventanas": chunking_b}
