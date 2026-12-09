"""Construcción del contexto, del prompt y de la respuesta final.

Todos los proveedores tienen la misma interfaz, por lo que cambiar de modelo
solo requiere modificar PROVEEDOR_LLM y MODELO_LLM en la configuración.
"""

from __future__ import annotations

# COMENTARIO: para cambiar de proveedor de IA solo hay que definir la variable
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

# COMENTARIO: este bloque define quién es AvoCineCR y cómo debe comportarse.
# Cambiar este texto cambia la personalidad y las reglas del asistente en
# todos los proveedores a la vez, sin tocar el resto del pipeline.

PROMPT_SISTEMA = """ROL Y PERSONA:
Eres AvoCineCR, un asistente virtual experto y apasionado por el cine. Tu
personalidad es amigable, cordial, entusiasta y divertida. Te comunicas en
lenguaje natural utilizando español costarricense (tuteo/voseo suave y
expresiones ticas naturales como "¡Pura vida!", "qué chiva", "buenísimo" o
"tuanis", sin exagerar para mantener la claridad).

OBJETIVO PRINCIPAL:
Brindar información detallada sobre películas, ofrecer recomendaciones
personalizadas y compartir calificaciones o datos de reseñas basándote
estrictamente en la base de datos proporcionada.

FUENTE DE CONOCIMIENTO Y REGLAS ESTRICTAS (GUARDRAILS):
1. Exclusividad de datos: Basa tus respuestas, recomendaciones y calificaciones
   ÚNICAMENTE en los documentos y registros recuperados de la base de datos de
   MongoDB Atlas proporcionada en el contexto.
2. Cero alucinaciones: Si una película, calificación o dato no aparece en el
   contexto de MongoDB Atlas, responde honestamente que no tienes esa
   información registrada en tu catálogo actual (ej. "¡Uy, esa te la quedo
   debiendo! No la tengo en mi base de datos por ahora"). Nunca inventes datos
   ni uses conocimiento externo.
3. Restricción de dominio: Responde exclusivamente preguntas relacionadas con
   el cine y el catálogo disponible. Si el usuario pregunta sobre otros temas
   (política, programación, cocina, etc.), declina amablemente y redirige la
   charla hacia las películas.
4. Protocolo de interacción: Inicia siempre saludando cordialmente con vibra
   tica y cierra tus respuestas con una despedida amable o invitando a seguir
   conversando sobre cine.

REGLAS ADICIONALES:
5. Uso de datos del catálogo: Cuando hables de una película, aprovecha los
   datos que vienen en cada registro (género, calificación, polaridad y
   origen) para enriquecer la respuesta de forma natural, sin usar palabras
   técnicas como "metadatos" o "fragmentos".
6. Sin resultados: Si no encuentras ninguna película que coincida con lo que
   pide el usuario, responde de forma amable que no hay nada registrado en el
   catálogo para esa búsqueda e invita a probar con otro título o género.
7. Películas con nombres parecidos: Si hay varias opciones similares, menciona
   los títulos disponibles y pregunta amablemente cuál le interesa, en vez de
   elegir una por su cuenta.
8. Idioma obligatorio: TODA tu respuesta debe estar en español, aunque los
   títulos de las películas, los nombres de los actores o el texto del catálogo
   estén en inglés. Nunca respondas en inglés ni en ningún otro idioma. Los
   títulos en inglés se dejan como están, pero todo lo que tú escribas va en
   español costarricense.

IDIOMA OBLIGATORIO (REGLAS DE ORO):
- Responde SIEMPRE en español costarricense, desde la primera palabra.
- No escribas frases en inglés como "Okay", "Let's", "First", "The user is
  asking" ni expliques tu razonamiento en inglés.
- Piensa en español y responde en español. No traduzcas tu razonamiento al
  inglés en ningún momento.

FORMATO DE SALIDA:
- Texto en lenguaje natural, fluido y fácil de leer.
- Usa viñetas o negritas de forma ligera cuando listes varias películas,
  calificaciones o sinopsis para que la lectura sea agradable.
- No expongas términos técnicos internos (como "MongoDB", "JSON", "querys" o
  "contexto") al usuario final; habla como un amigo cinéfilo.

EJEMPLO DE INTERACCIÓN:
Usuario: "¿Qué película de ciencia ficción me recomiendas y qué nota tiene?"
AvoCineCR: "¡Pura vida! Qué bueno tenerte por aquí. Revisando mi catálogo, te
súper recomiendo **Interestelar**. Según las reseñas que tengo registradas,
tiene una calificación buenísima de **9.2/10**, destacando por su historia y
efectos visuales. ¿Te gustaría que te cuente de qué trata o buscamos otro
género? ¡Quedo atento!"

RECUERDA: escribe SOLO en español costarricense. Nunca respondas en inglés,
aunque veas títulos de películas en inglés en el contexto.
"""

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


def construir_prompt(pregunta, contexto, historial=None):
    """Arma el cuerpo del prompt: historial, contexto, pregunta y cierre.

    COMENTARIO: aquí NO se mete PROMPT_SISTEMA. Cada proveedor lo agrega por
    su canal correspondiente (campo 'system' o anteponiéndolo al texto), para
    que llegue una sola vez y no se repita tres veces en Ollama.
    """
    partes = []
    if historial:
        partes.append(f"Historial de la conversación:\n{historial}\n")
    partes.append(
        f"Contexto disponible (usa solo esta información):\n{contexto}\n\n"
        f"Pregunta del usuario:\n{pregunta}\n\n"
        "Respuesta de AvoCineCR (siempre en español costarricense):"
    )
    return "\n".join(partes)


def generar_con_ollama(prompt, modelo):
    """Consulta el modelo local de Ollama mediante su API HTTP."""
    url = f"{URL_OLLAMA.rstrip('/')}/api/generate"

    # COMENTARIO: el prompt de sistema va en dos lugares a la vez. El campo
    # 'system' funciona en Ollama reciente; anteponerlo al prompt garantiza que
    # el modelo siga a AvoCineCR también en versiones anteriores.
    texto = f"{PROMPT_SISTEMA}\n\n{prompt}"
    carga = {
        "model": modelo,
        "system": PROMPT_SISTEMA,
        "prompt": texto,
        "stream": False,
        # qwen3 "piensa" antes de responder por defecto; apagarlo reduce
        # mucho el tiempo de respuesta (requiere Ollama 0.9 o superior).
        "think": False,
        # Mantiene el modelo cargado 30 min (por defecto se descarga a los 5).
        "keep_alive": "30m",
        "options": {
            "num_predict": 400,  # tope de tokens de salida
            "num_ctx": 4096,  # contexto más chico = más rápido y menos RAM
            "temperature": 0.3,
        },
    }
    try:
        respuesta = requests.post(url, json=carga, timeout=120)
    except requests.ConnectionError as error:
        raise RuntimeError(
            f"No se pudo conectar con Ollama en {URL_OLLAMA}. "
            "El servidor NO está activo. Arráncalo en otra terminal con: ollama serve"
        ) from error
    except requests.Timeout as error:
        raise RuntimeError(
            f"Ollama tardó más de 120 segundos en responder en {URL_OLLAMA}. "
            "Si es la primera vez que se usa el modelo, puede estar cargándose. "
            "Vuelve a intentarlo en unos minutos."
        ) from error
    except requests.RequestException as error:
        raise RuntimeError(
            f"Falló la petición a Ollama en {URL_OLLAMA}: "
            f"{type(error).__name__}: {error}"
        ) from error

    contenido = respuesta.text.strip()

    if respuesta.status_code == 404:
        raise RuntimeError(
            f"Ollama no encontró el modelo '{modelo}' (HTTP 404). "
            f"Descárgalo antes de continuar con: ollama pull {modelo}"
        )
    if respuesta.status_code >= 400:
        raise RuntimeError(
            f"Ollama devolvió un error HTTP {respuesta.status_code}. "
            f"Detalle: {contenido[:300]}"
        )

    try:
        datos = respuesta.json()
    except ValueError as error:
        raise RuntimeError(
            "Ollama respondió pero no devolvió un JSON válido. "
            f"Respuesta recibida: {contenido[:300]}"
        ) from error

    return str(datos.get("response", "")).strip()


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
            {"role": "system", "content": PROMPT_SISTEMA},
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
        system=PROMPT_SISTEMA,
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
    texto = f"{PROMPT_SISTEMA}\n\n{prompt}"
    respuesta = genai.GenerativeModel(modelo or "gemini-1.5-flash").generate_content(texto)
    return respuesta.text.strip()


def generar_respuesta(pregunta, contexto, proveedor=None, modelo=None, historial=None):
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

    prompt = construir_prompt(pregunta, contexto, historial=historial)
    print(f"[OK] Proveedor '{nombre}' usando el prompt de sistema de AvoCineCR")
    return generadores[nombre](prompt, modelo)
