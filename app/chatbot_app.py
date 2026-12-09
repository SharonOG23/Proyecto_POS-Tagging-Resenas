"""
AvoCineCR - Interfaz Plotly Dash.   Lanzar con:  python app/chatbot_app.py   ->  http://127.0.0.1:8050
Flujo: Inicio -> Crea tu avatar -> Sala de cine (chat con memoria + RAG + clasificador).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from app import config as cfg
conectores = cfg.importar("conectores")
ChatbotEngine = cfg.importar("chatbot_engine").ChatbotEngine

motor = ChatbotEngine()
conectores.precargar()   # carga el RAG y el clasificador al arrancar (la primera pregunta no tarda)

CHIPS = {
    "😱 Terror impredecible": "Recomiéndame una película de terror que no sea predecible",
    "😂 Críticas a comedias": "¿Qué critican más en las comedias?",
    "🎭 Un drama top": "Quiero un drama muy bien valorado, ¿cuál me sugieres?",
    "🔁 Dame otra parecida": "Dame otra parecida",
    "🎲 Sorpréndeme": "Sorpréndeme con algo",
}

# ------------------------------------------------------------------ Avatar
CARAS = {"🐱": "Gato", "🥑": "Aguacate", "🐶": "Perro", "🦊": "Zorro", "🐼": "Panda"}
LENTES = {"👓": "Lentes 3D", "🕶️": "De sol", "": "Ninguno"}
SNACKS = {"🍿": "Palomitas", "🥤": "Refresco", "🍫": "Chocolate", "🌮": "Taco"}
EXTRAS = {"🎟️": "Entrada", "🎬": "Claqueta", "🎩": "Sombrero", "👑": "Corona"}
DEFAULT_AVATAR = {"name": "Cinéfilo", "face": "🐱", "glasses": "👓", "snack": "🍿", "extra": "🎟️"}


def avatar_view(a, size=170):
    return html.Div(
        [html.Div(a["face"], className="av-face"), html.Div(a["glasses"], className="av-glasses"),
         html.Div(a["snack"], className="av-snack"), html.Div(a["extra"], className="av-extra")],
        className="avatar", style={"width": size, "height": size, "fontSize": size})


def radio(id_, opts, value):
    return dcc.RadioItems(id=id_, options=[{"label": f" {k} {v}", "value": k} for k, v in opts.items()],
                          value=value, inline=True, className="radio")


# ------------------------------------------------------------------ Pantallas
def pantalla_inicio():
    return html.Div(html.Div([
        html.Img(src="/assets/AvoCineCR.jpg", className="logo"),
        html.Button("▶  INICIAR", id="start-btn", className="btn-gold")], className="marquee"), className="center")


def pantalla_avatar():
    return html.Div(html.Div([
        html.H1("🎬 ¡Crea tu avatar!"),
        html.P("Elige tu outfit de cine antes de entrar a la sala"),
        html.Div([
            html.Div(id="avatar-preview", className="preview"),
            html.Div([
                html.Label("Tu nombre"),
                dcc.Input(id="av-name", value="", placeholder="¿Cómo te llamas?", maxLength=16, className="input-text"),
                html.Label("Personaje"), radio("av-face", CARAS, "🐱"),
                html.Label("Lentes"), radio("av-glasses", LENTES, "👓"),
                html.Label("Snack"), radio("av-snack", SNACKS, "🍿"),
                html.Label("Extra"), radio("av-extra", EXTRAS, "🎟️"),
            ], className="controls"),
        ], className="av-row"),
        html.Button("🎟️  Entrar a la sala", id="finish-btn", className="btn-gold"),
    ], className="ticket-card"), className="center")


def pantalla_chat():
    return html.Div([
        html.Div(id="topbar", className="topbar"),
        html.Div(html.Div(id="chat-box", className="chat-box"), className="screen"),
        html.Div([html.Button(lbl, id={"type": "chip", "g": lbl}, className="chip") for lbl in CHIPS], className="chips"),
        html.Div([
            dcc.Input(id="user-input", placeholder="Pregúntame por una película, serie o género... 🍿",
                      className="input-chat", n_submit=0),
            html.Button("Enviar", id="send-btn", className="btn-gold small"),
            dcc.Loading(html.Div(id="busy"), type="circle", color="#e8b923", className="busywrap"),
        ], className="inputbar"),
        html.Div("🪑 " * 14, className="seats"),
    ], className="cinema")


# ------------------------------------------------------------------ App
app = Dash(__name__, assets_folder=str(ROOT / "assets"), suppress_callback_exceptions=True, title="AvoCineCR")

app.index_string = """<!DOCTYPE html>
<html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
*{box-sizing:border-box}
body{margin:0;font-family:'Trebuchet MS',Verdana,sans-serif;color:#fff3dc;
 background:radial-gradient(ellipse at top,#7a0f1f 0%,#3b0610 55%,#14030a 100%);min-height:100vh}
.theater{min-height:100vh;padding:20px;
 background-image:repeating-linear-gradient(90deg,rgba(0,0,0,.25) 0 26px,rgba(0,0,0,0) 26px 60px)}
.center{display:flex;justify-content:center;align-items:center;min-height:92vh}
.marquee{background:#fff;border-radius:22px;padding:26px 26px 30px;text-align:center;max-width:430px;width:100%;
 border:10px solid #e8b923;box-shadow:0 0 0 4px #7a0f1f,0 0 40px rgba(255,200,60,.55)}
.logo{width:100%;border-radius:12px}
.btn-gold{background:linear-gradient(#ffd54a,#e0a30f);color:#4a0a14;border:none;border-radius:40px;
 padding:14px 38px;font-size:20px;font-weight:800;cursor:pointer;letter-spacing:2px;margin-top:14px;
 box-shadow:0 5px 0 #a06f00,0 8px 18px rgba(0,0,0,.4);transition:transform .1s}
.btn-gold:hover{transform:translateY(-2px)} .btn-gold:active{transform:translateY(3px);box-shadow:0 2px 0 #a06f00}
.btn-gold.small{padding:10px 22px;font-size:16px;margin:0}
.ticket-card{background:#fff3dc;color:#4a0a14;border-radius:20px;padding:26px;max-width:760px;width:100%;
 text-align:center;border:3px dashed #b3261e;box-shadow:0 0 40px rgba(255,200,60,.4)}
.ticket-card h1{margin:0 0 4px}
.av-row{display:flex;flex-wrap:wrap;gap:24px;justify-content:center;align-items:center;margin-top:14px}
.preview{background:#4a0a14;border-radius:50%;padding:24px;box-shadow:inset 0 0 25px #000}
.controls{text-align:left;min-width:260px;flex:1}
.controls label{font-weight:800;display:block;margin-top:10px}
.radio label{display:inline-block;margin:4px 8px 0 0;font-weight:500;background:#fff;border:2px solid #e8b923;
 border-radius:20px;padding:3px 10px;cursor:pointer}
.input-text,.input-chat{border:2px solid #e8b923;border-radius:12px;padding:10px;font-size:15px;width:100%;outline:none;
 color:#2b0509;background:#fff;font-family:inherit}
.input-text::placeholder,.input-chat::placeholder{color:#8a6a6a;opacity:1}
.avatar{position:relative;margin:auto}
.av-face{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:.52em;line-height:1}
.av-glasses{position:absolute;top:34%;left:0;right:0;text-align:center;font-size:.27em;line-height:1}
.av-snack{position:absolute;bottom:-4%;left:-6%;font-size:.28em;line-height:1}
.av-extra{position:absolute;top:-8%;right:-6%;font-size:.25em;line-height:1}
.topbar .avatar{margin:0;flex:none;background:#4a0a14;border-radius:50%;box-shadow:inset 0 0 10px #000,0 0 0 3px #e8b923}
.cinema{max-width:900px;margin:0 auto;display:flex;flex-direction:column;gap:12px}
.topbar{display:flex;align-items:center;gap:16px;background:rgba(0,0,0,.35);padding:8px 18px 8px 26px;border-radius:14px;border-bottom:3px solid #e8b923}
.topbar .sub{font-size:13px;opacity:.8}
.modo{margin-left:auto;text-align:right;font-size:12px;line-height:1.5;background:rgba(0,0,0,.4);padding:6px 10px;border-radius:10px}
.screen{background:#0b0b12;border:6px solid #2a2a35;border-radius:10px 10px 40px 40px/10px 10px 24px 24px;
 padding:14px;box-shadow:0 0 45px rgba(255,235,170,.35),inset 0 0 60px rgba(120,140,255,.12)}
.chat-box{height:54vh;overflow-y:auto;display:flex;flex-direction:column-reverse;gap:10px;padding:6px}
.bubble{max-width:88%;padding:10px 14px;border-radius:16px;line-height:1.4}
.bot{background:#fff3dc;color:#4a0a14;align-self:flex-start;border-bottom-left-radius:4px}
.user{background:#e0a30f;color:#2b0509;align-self:flex-end;border-bottom-right-radius:4px;font-weight:600}
.md p{margin:0 0 6px}
.meta{font-size:11px;color:#8a5a5a;margin-top:6px}
.src-title{font-size:12px;font-weight:800;letter-spacing:1px;color:#b3261e;margin:10px 0 4px}
.src{background:#fff;border-left:6px dashed #b3261e;border-radius:8px;padding:7px 10px;margin-top:6px}
.src .frag{font-size:13px;color:#444;margin-top:3px}
.badge{display:inline-block;font-size:11px;border-radius:10px;padding:1px 8px;margin-left:6px;background:#eee;color:#444}
.pol-positiva{background:#d6f5d6;color:#14591b}.pol-negativa{background:#fbd5d5;color:#8a1010}.pol-intermedia{background:#fdeec2;color:#7a5600}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.chip{background:#4a0a14;color:#ffd54a;border:2px solid #e8b923;border-radius:20px;padding:6px 14px;cursor:pointer;font-weight:700}
.chip:hover{background:#e8b923;color:#4a0a14}
.inputbar{display:flex;gap:10px;align-items:center}
.busywrap{min-width:34px}
.seats{text-align:center;font-size:22px;opacity:.55;letter-spacing:2px;overflow:hidden;white-space:nowrap}
</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

app.layout = html.Div([
    dcc.Store(id="screen", data="inicio"),
    dcc.Store(id="avatar", data=DEFAULT_AVATAR),
    dcc.Store(id="chat", data=[]),
    html.Div(pantalla_inicio(), id="page-inicio"),
    html.Div(pantalla_avatar(), id="page-avatar", style={"display": "none"}),
    html.Div(pantalla_chat(), id="page-chat", style={"display": "none"}),
], className="theater")


@app.callback(Output("page-inicio", "style"), Output("page-avatar", "style"), Output("page-chat", "style"),
              Input("screen", "data"))
def mostrar(screen):
    ver, ocultar = {"display": "block"}, {"display": "none"}
    return (ver if screen == "inicio" else ocultar, ver if screen == "avatar" else ocultar,
            ver if screen == "chat" else ocultar)


@app.callback(Output("topbar", "children"), Input("avatar", "data"))
def barra_superior(avatar):
    rag = "✅ real" if conectores.ESTADO["rag"] == "real" else "🧪 demo"
    clf = "✅ real" if conectores.ESTADO["clasificador"] == "real" else "🧪 demo"
    return [avatar_view(avatar, 64),
            html.Div([html.B(f"Sala 1 · {cfg.NOMBRE_BOT}CR"), html.Div(f"Butaca de {avatar['name']}", className="sub")]),
            html.Div([html.Div(f"RAG: {rag} · Clasificador: {clf}"), html.Div(f"Generador: {motor.info_generador()}")],
                     className="modo")]


@app.callback(Output("avatar-preview", "children"), Input("av-face", "value"), Input("av-glasses", "value"),
              Input("av-snack", "value"), Input("av-extra", "value"))
def vista_previa(face, glasses, snack, extra):
    return avatar_view({"face": face, "glasses": glasses, "snack": snack, "extra": extra})


@app.callback(Output("screen", "data"), Output("avatar", "data"), Output("chat", "data"),
              Input("start-btn", "n_clicks"), Input("finish-btn", "n_clicks"),
              State("av-name", "value"), State("av-face", "value"), State("av-glasses", "value"),
              State("av-snack", "value"), State("av-extra", "value"), prevent_initial_call=True)
def navegar(start, finish, name, face, glasses, snack, extra):
    if ctx.triggered_id == "start-btn" and start:
        return "avatar", no_update, no_update
    if ctx.triggered_id == "finish-btn" and finish:
        av = {"name": (name or "").strip() or "Cinéfilo", "face": face, "glasses": glasses or "",
              "snack": snack, "extra": extra}
        saludo = {"role": "bot", "saludo": True, "chunks": [],
                  "text": f"¡Bienvenido a la sala, {av['name']}! 🍿 Soy {cfg.NOMBRE_BOT}. Pregúntame qué opina el público de una "
                          "película o serie, pide recomendaciones por género, o toca un botón."}
        return "chat", av, [saludo]
    return no_update, no_update, no_update


@app.callback(Output("chat", "data", allow_duplicate=True), Output("user-input", "value"), Output("busy", "children"),
              Input("send-btn", "n_clicks"), Input("user-input", "n_submit"), Input({"type": "chip", "g": ALL}, "n_clicks"),
              State("user-input", "value"), State("chat", "data"), prevent_initial_call=True)
def responder(send, submit, chips, texto, chat):
    trig = ctx.triggered[0] if ctx.triggered else None
    if not trig or not trig["value"]:
        return no_update, no_update, no_update
    if isinstance(ctx.triggered_id, dict):
        texto = CHIPS[ctx.triggered_id["g"]]
    if not texto or not texto.strip():
        return no_update, no_update, no_update
    chat = chat or []
    historial = [{"role": "assistant" if m["role"] == "bot" else "user", "content": m["text"], "chunks": m.get("chunks", [])}
                 for m in chat if not m.get("saludo")]
    res = motor.responder(texto, historial)
    cat = res["categoria"].get("etiqueta")
    info = " · ".join(filter(None, [
        f"🏷️ {cfg.CAMPO_FILTRO}: {cat}{' (filtrado)' if res['filtrado'] else ''}" if cat else "",
        f"⚙️ {motor.info_generador() if res['modo'] == 'llm' else res['modo']}"]))
    chat = chat + [{"role": "user", "text": texto, "chunks": []},
                   {"role": "bot", "text": res["texto"], "chunks": res["chunks"], "info": info}]
    return chat, "", ""


def grafico(chunks):
    prom = {}
    for c in chunks:
        if c.get("calificacion") is not None:
            prom.setdefault(c["titulo_obra"], []).append(c["calificacion"])
    if len(prom) < 2:
        return None
    titulos = list(prom)
    vals = [round(sum(v) / len(v), 1) for v in prom.values()]
    fig = go.Figure(go.Bar(x=vals, y=titulos, orientation="h", marker_color="#e8b923",
                           text=[f"⭐ {v}" for v in vals], textposition="inside"))
    fig.update_layout(height=50 + 38 * len(titulos), margin=dict(l=0, r=10, t=26, b=0),
                      title=dict(text="Calificación promedio en las reseñas recuperadas", font=dict(size=12)),
                      xaxis=dict(range=[0, 10], visible=False), yaxis=dict(autorange="reversed"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#4a0a14", size=11))
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def tarjeta_fuente(c):
    frag = c["texto"][:220] + ("…" if len(c["texto"]) > 220 else "")
    cal = f"⭐ {c['calificacion']:g}/10" if c.get("calificacion") is not None else ""
    return html.Div([
        html.Div([html.B(c["titulo_obra"]), html.Span(c["genero_principal"], className="badge"),
                  html.Span(c["polaridad"], className=f"badge pol-{c['polaridad'].lower()}"),
                  html.Span(f"reseña {c['origen_texto']}", className="badge"), html.Span(f" {cal}", className="badge")]),
        html.Div(f"“{frag}”", className="frag")], className="src")


@app.callback(Output("chat-box", "children"), Input("chat", "data"), State("avatar", "data"))
def pintar_chat(chat, avatar):
    out = []
    for m in chat or []:
        if m["role"] == "user":
            out.append(html.Div(f"{avatar['face']}{avatar['glasses']} {m['text']}", className="bubble user"))
            continue
        hijos = [dcc.Markdown(m["text"], className="md")]
        if m.get("chunks"):
            hijos.append(html.Div("📚 RESEÑAS CONSULTADAS", className="src-title"))
            hijos += [tarjeta_fuente(c) for c in m["chunks"]]
            g = grafico(m["chunks"])
            if g:
                hijos.append(g)
        if m.get("info"):
            hijos.append(html.Div(m["info"], className="meta"))
        out.append(html.Div(hijos, className="bubble bot"))
    return out[::-1]  # column-reverse: lo más nuevo abajo


if __name__ == "__main__":
    app.run(debug=True)