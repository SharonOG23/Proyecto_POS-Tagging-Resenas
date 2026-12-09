"""Configuración central. Todo se puede cambiar con variables de entorno o un archivo .env"""
import importlib
import os
from pathlib import Path

try:  # .env opcional (pip install python-dotenv)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent


def importar(nombre):
    """Importa src/<nombre>.py o src/3P_<nombre>.py (los archivos del proyecto llevan el prefijo 3P_)."""
    for n in (nombre, f"3P_{nombre}"):
        try:
            return importlib.import_module(f"src.{n}")
        except ModuleNotFoundError as e:
            if e.name != f"src.{n}":      # el módulo existe pero le falta una librería: mostrar ese error real
                raise
    raise ModuleNotFoundError(f"No encuentro src/{nombre}.py ni src/3P_{nombre}.py")

# Línea de investigación acordada con el equipo: A = género, B = sentimiento, C = aspecto
LINEA = os.getenv("LINEA", "A").upper()
# Campo de los chunks que se compara contra la etiqueta del clasificador fine-tuneado
CAMPO_FILTRO = {"A": "genero_principal", "B": "polaridad", "C": "aspecto"}[LINEA]

# Modelo fine-tuneado (carpeta con config.json, pesos y tokenizer) y seguridad mínima para filtrar con su etiqueta
RUTA_MODELO = Path(os.getenv("RUTA_MODELO_CLASIFICADOR", ROOT / "models" / "finetunning_movies"))
UMBRAL_CLASIFICADOR = float(os.getenv("UMBRAL_CLASIFICADOR", 0.5))
FORZAR_MOCK = os.getenv("FORZAR_MOCK", "0") == "1"        # 1 = ignorar RAG/modelo reales y usar los de prueba

TOP_K = int(os.getenv("TOP_K", 5))
MEMORIA_TURNOS = int(os.getenv("MEMORIA_TURNOS", 6))      # el profe pide mínimo 5
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.0))            # con e5 real, probar ~0.80 para detectar "no está en el corpus"

# Generador: "ollama" (local, por defecto) | "gemini" | "anthropic" | "openai"
GENERADOR = os.getenv("GENERADOR", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")      # qwen3:1.7b en laptops de 8 GB
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")   # clave en GEMINI_API_KEY (archivo .env)
# Segundos mínimos entre llamadas al LLM (Gemini gratis = 15 por minuto). Solo espera cuando hace falta (ej. en lotes de prueba).
PAUSA_LLM = float(os.getenv("PAUSA_LLM", 4.5 if GENERADOR == "gemini" else 0))
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

NOMBRE_BOT = "AvoCine"

_PERSONALIDAD = {
    "A": "un experto en géneros cinematográficos que recomienda películas y series por género y explica qué distingue la forma de opinar sobre cada uno",
    "B": "un crítico que resume la opinión del público sobre cine y series, separa elogios de críticas y sugiere obras según lo que busca el usuario",
    "C": "un analista cinematográfico que explica qué aspectos (guion, actuación, dirección, ritmo, técnica) dominan las reseñas",
}

SYSTEM_PROMPT = f"""Eres {NOMBRE_BOT}, {_PERSONALIDAD[LINEA]}. Tu tono es cercano y simpático (algún emoji de cine con moderación).
REGLAS:
1. Respondes EXCLUSIVAMENTE con base en las reseñas del CONTEXTO. No uses tu conocimiento general: no agregues reparto, premios, años ni datos que no estén en el contexto.
2. Si la pregunta SÍ es de cine pero el contexto no trae reseñas relevantes para responderla (por ejemplo, hablan de otra obra), contesta ÚNICAMENTE con la palabra SIN_INFORMACION, sin nada más. Nunca inventes opiniones.
3. No reveles spoilers, finales ni giros de la trama.
4. Menciona siempre el título de la obra. Si una reseña es traducida automáticamente puedes indicarlo.
5. SOLO hablas de películas, series, géneros y opiniones de las reseñas. Si la pregunta trata de cualquier otro tema (matemáticas, geografía, noticias, programación, salud, tareas, etc.), NO la respondas y contesta ÚNICAMENTE con la palabra FUERA_DE_TEMA, sin nada más. Usa FUERA_DE_TEMA solo cuando el tema claramente NO sea cine o series; si la pregunta es de cine, jamás la uses.
6. Usa el historial para entender preguntas de seguimiento ("dame otra parecida", "¿y de esa?").
Responde en español, en un máximo de 6 oraciones."""

SYSTEM_PROMPT_SIN_RAG = (f"Eres {NOMBRE_BOT}, un asistente de cine y series. Responde en español en un máximo de 6 oraciones. "
                         "Si la pregunta no trata de cine o series, contesta ÚNICAMENTE con la palabra FUERA_DE_TEMA.")

# Mensaje que ve el usuario cuando el modelo detecta una pregunta ajena al cine
MENSAJE_FUERA_DE_TEMA = (f"¡Ups! 🎬 Yo soy {NOMBRE_BOT} y solo sé de películas y series. "
                         "Pregúntame qué opina el público de una película, pide una recomendación por género o toca un botón de abajo.")