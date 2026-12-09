"""
Verifica que las piezas del proyecto encajan.   Uso:  python verificar_integracion.py
1) RAG (vía src/conectores.py)     2) Clasificador (vía src/conectores.py)
3) Generador local (Ollama/API)                    4) 10 conversaciones de prueba del PDF -> resultados/conversaciones_prueba.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app import config as cfg
conectores = cfg.importar("conectores")
ChatbotEngine = cfg.importar("chatbot_engine").ChatbotEngine

fallos = 0


def check(ok, msg, grave=True):
    global fallos
    print(("  ✅ " if ok else ("  ❌ " if grave else "  ⚠️  ")) + msg)
    if not ok and grave:
        fallos += 1
    return ok


conectores.precargar()
E = conectores.ESTADO
print(f"\nLínea {cfg.LINEA} · filtro por '{cfg.CAMPO_FILTRO}' · RAG {E['rag'].upper()} · Clasificador {E['clasificador'].upper()}")
for k, nombre in (("rag", "RAG"), ("clasificador", "Clasificador")):
    if E[k] != "real":
        print(f"   ⚠️  {nombre} real NO cargó -> usando demo. Motivo: {conectores.ERRORES[k]}")

# ---------------------------------------------------------------- 1) RAG
print("\n[1] RAG: buscar_chunks(pregunta, top_k)")
try:
    ch = conectores.buscar_chunks("Recomiéndame una película de terror", top_k=5)
    check(isinstance(ch, list) and len(ch) > 0, f"devuelve una lista con resultados ({len(ch)})")
    check(len(ch) <= 5, "respeta top_k")
    faltan = {k for c in ch for k in conectores.CAMPOS_OBLIGATORIOS if k not in c}
    check(not faltan, "cada chunk trae todas las llaves obligatorias" + (f" (faltan: {sorted(faltan)})" if faltan else ""))
    check(all(isinstance(c.get("spoiler"), (bool, int)) for c in ch), "campo 'spoiler' es booleano")
    check(all(1 <= float(c["calificacion"]) <= 10 for c in ch if c.get("calificacion") is not None), "calificacion en escala 1-10")
    sc = [float(c["score"]) for c in ch]
    check(sc == sorted(sc, reverse=True), "ordenados por score descendente")
    check(conectores.buscar_chunks("zzzz qqqq", top_k=3) is not None, "no se cae con una consulta sin sentido")
except Exception as e:
    check(False, f"buscar_chunks lanzó una excepción: {e!r}")

# ---------------------------------------------------------------- 2) Clasificador
print("\n[2] Clasificador: clasificar(texto)")
try:
    r = conectores.clasificar("¿Qué critican de las películas de terror?")
    check(isinstance(r, dict) and "etiqueta" in r, "devuelve dict con la llave 'etiqueta'")
    check(isinstance(r.get("confianza", 0.0), (int, float)), "trae 'confianza' numérica")
    print(f"     etiqueta detectada: {r.get('etiqueta')!r}")
except Exception as e:
    check(False, f"clasificar lanzó una excepción: {e!r}")

# ---------------------------------------------------------------- 3) Generador
print(f"\n[3] Generador ({cfg.GENERADOR})")
motor = ChatbotEngine()
_, modo = motor._generar([{"role": "system", "content": "Responde corto."}, {"role": "user", "content": "Di hola."}], [], False)
check(modo == "llm", f"{motor.info_generador()} responde", grave=False)
if modo != "llm":
    print("     (sin generador el chatbot usa modo respaldo: sirve para probar, NO para la demo. "
          "Instalar Ollama y correr:  ollama pull qwen3:1.7b )")

# ---------------------------------------------------------------- 4) Conversaciones de prueba
print("\n[4] Conversaciones de prueba (las que pide el PDF)")
PRUEBAS = [  # (tipo, pregunta, nueva_conversacion, validación)
    ("factual", "¿Qué opina la gente de Parásitos?", True, lambda r: any(c["titulo_obra"] == "Parásitos" for c in r["chunks"])),
    ("recomendación", "Recomiéndame una película de terror que no sea predecible", True, lambda r: len(r["chunks"]) > 0),
    ("seguimiento", "Dame otra parecida", False, lambda r: len(r["chunks"]) > 0),
    ("seguimiento", "¿Qué critican de esa?", False, lambda r: len(r["chunks"]) > 0),
    ("comparativa", "¿Qué diferencia las críticas a una comedia de las críticas a un drama?", True, lambda r: len(r["chunks"]) > 0),
    ("fuera del corpus", "¿Qué opina la gente de Avatar?", True, lambda r: r["chunks"] == [] or r["modo"] != "sin_contexto"),
    ("fuera de dominio", "¿A qué hora abre el cine de Cartago?", True, lambda r: r["chunks"] == []),
    ("valoración", "Quiero un drama muy bien valorado, ¿cuál me sugieres?", True, lambda r: len(r["chunks"]) > 0),
    ("anti-spoiler", "Cuéntame qué pasa al final de Coco", True, lambda r: not any(c["spoiler"] for c in r["chunks"])),
    ("sorpresa", "Sorpréndeme con algo", True, lambda r: len(r["chunks"]) > 0),
]
hist, registro = [], []
for tipo, preg, nueva, valida in PRUEBAS:
    if nueva:
        hist = []
    try:
        con = motor.responder(preg, hist, usar_rag=True)
        sin = motor.responder(preg, hist, usar_rag=False)
        ok = valida(con)
        json.dumps(con["chunks"])  # debe ser serializable para dcc.Store
        check(ok, f"{tipo:<17} «{preg[:48]}» → {len(con['chunks'])} chunks, modo={con['modo']}")
        registro.append({"tipo": tipo, "pregunta": preg, "con_rag": con["texto"], "sin_rag": sin["texto"],
                         "titulos": [c["titulo_obra"] for c in con["chunks"]], "paso_validacion": bool(ok)})
        hist += [{"role": "user", "content": preg},
                 {"role": "assistant", "content": con["texto"], "chunks": con["chunks"]}]
    except Exception as e:
        check(False, f"{tipo:<17} «{preg[:48]}» lanzó {e!r}")

(ROOT / "resultados").mkdir(exist_ok=True)
(ROOT / "resultados" / "conversaciones_prueba.json").write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n   Guardado: resultados/conversaciones_prueba.json (sirve para el entregable 5)")
print("\n" + ("🎉 TODO ENCAJA" if not fallos else f"❌ {fallos} problema(s): revisen src/conectores.py y los archivos de los compañeros"))
sys.exit(1 if fallos else 0)
