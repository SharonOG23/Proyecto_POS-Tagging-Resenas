"""
CAPA 3 (cerebro) - Motor del chatbot: memoria + RAG + clasificador + generador.
No depende de Dash: se puede probar en un notebook o con verificar_integracion.py.
"""
import logging
import os
import re
import time
import unicodedata

from app import config as cfg
conectores = cfg.importar("conectores")

log = logging.getLogger("chatbot")

SIN_INFO = ("No encontré reseñas sobre eso en mi base de datos 🎬. Solo puedo hablarte de lo que opina el público "
            "en las reseñas de películas y series que tengo. Prueba con un género o con el título de una obra.")


def _sin_acentos(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn").lower()


def _limpiar(c: dict) -> dict:
    """Fuerza tipos simples (str/float/bool) para que el chunk sea serializable a JSON (dcc.Store)."""
    d = dict(c)
    for k in ("texto", "titulo_obra", "genero_principal", "polaridad", "origen_texto", "fuente"):
        d[k] = str(d.get(k, "") or "")
    try:
        d["calificacion"] = float(d.get("calificacion"))
    except (TypeError, ValueError):
        d["calificacion"] = None
    d["spoiler"] = bool(d.get("spoiler", False))
    d["score"] = float(d.get("score", 1.0))
    return {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool, type(None)))}


_ORDINALES = {"primera": 0, "segunda": 1, "tercera": 2}
_SEGUIMIENTO = re.compile(r"\b(otra|otro|esa|ese|esta|este|primera|segunda|tercera|parecid\w*|similar\w*)\b")


class ChatbotEngine:
    """historial = lista de {"role": "user"|"assistant", "content": str, "chunks": [..] (opcional)}"""

    # ------------------------------------------------------------------ API pública
    def responder(self, pregunta: str, historial: list, usar_rag: bool = True) -> dict:
        historial = (historial or [])[-(cfg.MEMORIA_TURNOS * 2):]
        consulta, excluir = self._consulta(pregunta, historial)
        chunks, categoria, filtrado = [], {"etiqueta": None, "confianza": 0.0}, False

        if usar_rag:
            crudos = conectores.buscar_chunks(consulta, top_k=cfg.TOP_K * (4 if excluir else 2))
            chunks = [_limpiar(c) for c in crudos if float(c.get("score", 1.0)) >= cfg.MIN_SCORE]
            if "spoiler" not in pregunta.lower():                      # regla: sin spoilers
                chunks = [c for c in chunks if not c["spoiler"]]
            chunks = [c for c in chunks if c["titulo_obra"] not in excluir]
            try:
                categoria = conectores.clasificar(consulta) or categoria
            except Exception as e:  # si el clasificador falla, el chatbot sigue sin filtrar
                log.warning("Clasificador falló (%s); se responde sin filtrar.", e)
            chunks, filtrado = self._filtrar(chunks, categoria)
            chunks = chunks[:cfg.TOP_K]
            if not chunks:                                              # regla: honestidad sobre el corpus
                return dict(texto=SIN_INFO, chunks=[], categoria=categoria, filtrado=False,
                            modo="sin_contexto", consulta=consulta)

        mensajes = self._mensajes(pregunta, historial, chunks, usar_rag)
        texto, modo = self._generar(mensajes, chunks, usar_rag)
        if "SIN_INFORMACION" in texto.upper().replace(" ", "_"):          # regla: no inventar si el contexto no sirve
            return dict(texto=SIN_INFO, chunks=[], categoria=categoria, filtrado=False,
                        modo="sin_contexto", consulta=consulta)
        if "FUERA_DE_TEMA" in texto.upper():                            # regla: no desviarse del cine
            return dict(texto=cfg.MENSAJE_FUERA_DE_TEMA, chunks=[], categoria=categoria, filtrado=False,
                        modo="fuera_de_tema", consulta=consulta)
        return dict(texto=texto, chunks=chunks, categoria=categoria, filtrado=filtrado, modo=modo, consulta=consulta)

    def info_generador(self) -> str:
        return {"ollama": f"ollama · {cfg.OLLAMA_MODEL}", "anthropic": f"anthropic · {cfg.ANTHROPIC_MODEL}",
                "openai": f"openai · {cfg.OPENAI_MODEL}", "gemini": f"gemini · {cfg.GEMINI_MODEL}"}.get(cfg.GENERADOR, cfg.GENERADOR)

    # ------------------------------------------------------------------ memoria / preguntas de seguimiento
    def _consulta(self, pregunta, historial):
        """Convierte 'Dame otra parecida' o '¿Qué critican de esa?' en una consulta completa usando el historial."""
        q = _sin_acentos(pregunta)
        previos = [m for m in historial if m["role"] == "assistant" and m.get("chunks")]
        if previos and len(q.split()) <= 8 and _SEGUIMIENTO.search(q):
            titulos = []
            for c in previos[-1]["chunks"]:
                if c["titulo_obra"] not in titulos:
                    titulos.append(c["titulo_obra"])
            if re.search(r"otra|otro|parecid|similar", q):
                ultima = next((m["content"] for m in reversed(historial) if m["role"] == "user"), pregunta)
                return ultima, set(titulos)
            idx = next((i for w, i in _ORDINALES.items() if w in q), 0)
            return f"{titulos[min(idx, len(titulos) - 1)]} {pregunta}", set()
        return pregunta, set()

    # ------------------------------------------------------------------ integración RAG + clasificador
    @staticmethod
    def _filtrar(chunks, categoria):
        etiqueta = (categoria or {}).get("etiqueta")
        if not etiqueta:
            return chunks, False
        ok = [c for c in chunks if _sin_acentos(c.get(cfg.CAMPO_FILTRO, "")) == _sin_acentos(etiqueta)]
        return (ok, True) if ok else (chunks, False)

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def _mensajes(pregunta, historial, chunks, usar_rag):
        msgs = [{"role": "system", "content": cfg.SYSTEM_PROMPT if usar_rag else cfg.SYSTEM_PROMPT_SIN_RAG}]
        hist = list(historial)
        while hist and hist[0]["role"] != "user":                       # APIs exigen empezar por "user"
            hist = hist[1:]
        msgs += [{"role": m["role"], "content": m["content"]} for m in hist]
        if usar_rag:
            ctx = "\n".join(
                f"[{i}] «{c['titulo_obra']}» | género: {c['genero_principal']} | calificación: {c['calificacion']}/10 | "
                f"polaridad: {c['polaridad']} | reseña {c['origen_texto']}\n\"{c['texto'][:600]}\""
                for i, c in enumerate(chunks, 1))
            msgs.append({"role": "user", "content": f"CONTEXTO (reseñas recuperadas):\n{ctx}\n\nPREGUNTA: {pregunta}"})
        else:
            msgs.append({"role": "user", "content": pregunta})
        return msgs

    # ------------------------------------------------------------------ generación (local por defecto)
    def _generar(self, mensajes, chunks, usar_rag):
        for intento in range(3):
            try:
                self._esperar_turno()
                texto = self._llamar(mensajes)
                return re.sub(r"<think>.*?</think>", "", texto, flags=re.S).strip(), "llm"
            except Exception as e:
                msg = str(e)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and intento < 2:   # límite de peticiones por minuto
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    espera = min(float(m.group(1)) + 1 if m else 20, 45)
                    log.warning("Límite de peticiones del generador; espero %.0f s y reintento...", espera)
                    time.sleep(espera)
                    continue
                log.warning("Generador '%s' no disponible (%s). Usando modo respaldo.", cfg.GENERADOR, e)
                return self._respaldo(chunks, usar_rag), "respaldo"

    def _esperar_turno(self):
        """Respeta PAUSA_LLM entre llamadas (solo espera si la anterior fue muy reciente: lotes de prueba)."""
        falta = cfg.PAUSA_LLM - (time.time() - getattr(self, "_ultima_llamada", 0.0))
        if falta > 0:
            time.sleep(falta)
        self._ultima_llamada = time.time()

    @staticmethod
    def _llamar(mensajes):
        if cfg.GENERADOR == "ollama":
            import ollama
            msgs = [dict(m) for m in mensajes]
            msgs[-1]["content"] += "\n/no_think"                        # Qwen3: respuesta directa, más rápida
            return ollama.chat(model=cfg.OLLAMA_MODEL, messages=msgs, options={"temperature": 0.3})["message"]["content"]
        if cfg.GENERADOR == "gemini":
            from google import genai                                    # pip install google-genai
            cliente = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            contenido = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in mensajes[1:]]
            r = cliente.models.generate_content(
                model=cfg.GEMINI_MODEL, contents=contenido,
                config={"system_instruction": mensajes[0]["content"], "temperature": 0.3})
            return r.text
        if cfg.GENERADOR == "anthropic":
            import anthropic
            r = anthropic.Anthropic().messages.create(
                model=cfg.ANTHROPIC_MODEL, max_tokens=600, system=mensajes[0]["content"], messages=mensajes[1:])
            return r.content[0].text
        if cfg.GENERADOR == "openai":
            from openai import OpenAI
            r = OpenAI().chat.completions.create(model=cfg.OPENAI_MODEL, messages=mensajes, temperature=0.3)
            return r.choices[0].message.content
        raise ValueError(f"GENERADOR desconocido: {cfg.GENERADOR}")

    @staticmethod
    def _respaldo(chunks, usar_rag):
        """Sin LLM: arma la respuesta citando las reseñas recuperadas (para poder probar la app sin Ollama)."""
        if not usar_rag:
            return "⚠️ Sin RAG necesito un generador (LLM) y no está disponible ahora mismo."
        lineas = [f"• «{c['titulo_obra']}» ({c['calificacion']}/10, {c['polaridad']}): “{c['texto'][:150]}…”" for c in chunks[:3]]
        return "⚠️ *Modo respaldo (el generador no está disponible).* Esto encontré en las reseñas:\n\n" + "\n\n".join(lineas)