"""Construcción del contexto, del prompt y de la respuesta final.

Todos los proveedores tienen la misma interfaz, por lo que cambiar de modelo
solo requiere modificar PROVEEDOR_LLM y MODELO_LLM en la configuración.
"""

# IDICACIÓN: para cambiar de proveedor de IA solo hay que definir la variable
# de entorno PROVEEDOR_LLM con uno de estos valores: ollama, openai, claude o
# gemini, y MODELO_LLM con el nombre del modelo que se quiera usar.
# Ejemplos:
#   export PROVEEDOR_LLM=ollama
#   export MODELO_LLM=qwen3:4b
#
#   export PROVEEDOR_LLM=openai
#   export OPENAI_API_KEY=tu-clave-de-openai
#   export MODELO_LLM=gpt-3.5-turbo
#
#   export PROVEEDOR_LLM=claude
#   export ANTHROPIC_API_KEY=tu-clave-de-claude
#   export MODELO_LLM=claude-sonnet-4-20250514
#
#   export PROVEEDOR_LLM=gemini
#   export GOOGLE_API_KEY=tu-clave-de-gemini
#   export MODELO_LLM=gemini-1.5-flash
#
# Si no se define PROVEEDOR_LLM, se usa Ollama por defecto con qwen3:4b.

from __future__ import annotations

import os

import requests

try:
    from .config import PROVEEDOR_LLM, URL_OLLAMA
except ImportError:  # ejecución directa como script
    from config import PROVEEDOR_LLM, URL_OLLAMA


def construir_contexto(resultados):
    """Arma los bloques de contexto con el texto y los metadatos recuperados."""
    bloques = []
    for numero, resultado in enumerate(resultados, start=1):
        metadatos = resultado["metadatos"]
        bloques.append(
            f"[Fragmento {numero}]\n"
            f"Película: {metadatos.get('titulo_obra', 'Desconocido')}\n"
            f"Género: {metadatos.get('genero_principal', 'Desconocido')}\n"
            f"Calificación: {metadatos.get('calificacion', 'Desconocido')}\n"
            f"Polaridad: {metadatos.get('polaridad', 'Desconocido')}\n"
            f"Origen: {metadatos.get('origen_texto', 'Desconocido')}\n\n"
            f"{resultado['texto']}"
        )
    return "\n\n---\n\n".join(bloques)


def construir_prompt(pregunta, contexto):
    """Genera el prompt con la pregunta, el contexto y las instrucciones."""
    return (
        "Responde utilizando únicamente la información contenida en el contexto.\n"
        "Si la respuesta no aparece en el contexto, responde exactamente: "
        "'No tengo información suficiente'.\n"
        "No inventes datos ni uses información externa.\n\n"
        f"Contexto:\n{contexto}\n\n"
        f"Pregunta:\n{pregunta}\n\n"
        "Respuesta:"
    )


def generar_con_ollama(prompt, modelo):
    """Consulta el modelo local de Ollama mediante su API HTTP."""
    url = f"{URL_OLLAMA.rstrip('/')}/api/generate"
    try:
        respuesta = requests.post(
            url,
            json={"model": modelo, "prompt": prompt, "stream": False},
            timeout=120,
        )
        respuesta.raise_for_status()
        return respuesta.json().get("response", "").strip()
    except (requests.RequestException, ValueError) as error:
        raise RuntimeError(
            f"No se pudo consultar Ollama en {URL_OLLAMA}. Comprueba que el servidor "
            f"esté activo ('ollama serve') y que el modelo esté descargado "
            f"('ollama pull {modelo}')."
        ) from error


def generar_con_openai(prompt, modelo):
    """Genera la respuesta con OpenAI; requiere OPENAI_API_KEY."""
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError("Falta el paquete 'openai' para usar este proveedor") from error
    cliente = OpenAI()
    respuesta = cliente.chat.completions.create(
        model=modelo or "gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Responde solo con la información del contexto."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=300,
        temperature=0.3,
    )
    return respuesta.choices[0].message.content.strip()


def generar_con_claude(prompt, modelo):
    """Genera la respuesta con Claude; requiere ANTHROPIC_API_KEY."""
    try:
        from anthropic import Anthropic
    except ImportError as error:
        raise RuntimeError("Falta el paquete 'anthropic' para usar este proveedor") from error
    cliente = Anthropic()
    respuesta = cliente.messages.create(
        model=modelo or "claude-sonnet-4-20250514",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return respuesta.content[0].text.strip()


def generar_con_gemini(prompt, modelo):
    """Genera la respuesta con Gemini; requiere GOOGLE_API_KEY."""
    try:
        import google.generativeai as genai
    except ImportError as error:
        raise RuntimeError(
            "Falta el paquete 'google-generativeai' para usar este proveedor"
        ) from error
    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    respuesta = genai.GenerativeModel(modelo or "gemini-1.5-flash").generate_content(prompt)
    return respuesta.text.strip()


def generar_respuesta(pregunta, contexto, proveedor=None, modelo=None):
    """Construye el prompt y delega la generación en el proveedor indicado."""
    nombre = (proveedor or PROVEEDOR_LLM).strip().lower()
    generadores = {
        "ollama": generar_con_ollama,
        "openai": generar_con_openai,
        "claude": generar_con_claude,
        "gemini": generar_con_gemini,
    }
    if nombre not in generadores:
        raise ValueError(f"Proveedor desconocido: {nombre}. Usa {', '.join(generadores)}")

    prompt = construir_prompt(pregunta, contexto)
    return generadores[nombre](prompt, modelo)
