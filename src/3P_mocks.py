"""
Versiones DE PRUEBA (mock) del buscador RAG y del clasificador. Solo se usan cuando el RAG o el modelo reales
no se pueden cargar (ver src/conectores.py). Sirven para desarrollar la interfaz sin depender de los compañeros.
"""
import random
import re
import unicodedata

from app import config as cfg

def _r(texto, titulo, genero, cal, pol, origen, spoiler=False):
    return dict(texto=texto, titulo_obra=titulo, genero_principal=genero, calificacion=cal, polaridad=pol,
                origen_texto=origen, fuente="mock", spoiler=spoiler)


_CORPUS = [
    _r("Una crítica social brillante que mezcla comedia negra y suspenso. La tensión crece y no puedes predecir hacia dónde va.", "Parásitos", "Suspenso", 9, "positiva", "nativo"),
    _r("Buenas actuaciones, pero el ritmo me pareció irregular en la segunda mitad y esperaba algo más sorpresivo.", "Parásitos", "Suspenso", 5, "intermedia", "traducido"),
    _r("Terror psicológico que no se parece a nada: el miedo es lento y muy difícil de predecir.", "Hereditary", "Terror", 8, "positiva", "traducido"),
    _r("Demasiado lenta y sombría; el final me pareció exagerado y la película no logró asustarme.", "Hereditary", "Terror", 3, "negativa", "nativo"),
    _r("Una serie de terror que apuesta por la atmósfera y los diálogos; sus giros sorprenden y no son predecibles.", "Midnight Mass", "Terror", 8, "positiva", "nativo"),
    _r("Terror inteligente con crítica social; la tensión no te suelta y resulta imposible de predecir.", "Get Out", "Terror", 9, "positiva", "traducido"),
    _r("Recurre a sustos baratos y el terror se vuelve predecible muy pronto; esperaba mucho más.", "Smile", "Terror", 4, "negativa", "nativo"),
    _r("Comedia adolescente muy graciosa y con mucho corazón; los protagonistas tienen una química enorme.", "Superbad", "Comedia", 8, "positiva", "traducido"),
    _r("El humor vulgar se repite demasiado y varios chistes envejecieron mal; la comedia se siente larga.", "Superbad", "Comedia", 3, "negativa", "nativo"),
    _r("Una serie de comedia inteligente y optimista; los personajes y los gags funcionan temporada tras temporada.", "Brooklyn Nine-Nine", "Comedia", 9, "positiva", "nativo"),
    _r("Ciencia ficción emocionante con una banda sonora enorme; las escenas en el espacio son impresionantes.", "Interestelar", "Ciencia ficción", 9, "positiva", "traducido"),
    _r("La explicación científica es confusa y el guion se pierde en la tercera parte; demasiado largo.", "Interestelar", "Ciencia ficción", 4, "negativa", "nativo"),
    _r("Un romance sencillo basado en conversaciones; los diálogos son naturales y envuelven al espectador.", "Antes del amanecer", "Romance", 9, "positiva", "nativo"),
    _r("Un cuento oscuro de fantasía que conmueve; las actuaciones y la ambientación son memorables.", "El laberinto del fauno", "Fantasía", 10, "positiva", "traducido"),
    _r("Al final se revela el secreto de la familia y me hizo llorar muchísimo.", "Coco", "Animación", 9, "positiva", "nativo", spoiler=True),
    _r("Acción frenética y visualmente espectacular; casi no hay diálogos pero la historia se entiende.", "Mad Max: Furia en el camino", "Acción", 8, "positiva", "traducido"),
    _r("Un drama intenso con una de las mejores actuaciones de la televisión; la transformación del protagonista engancha.", "Breaking Bad", "Drama", 10, "positiva", "nativo"),
    _r("Un drama sobre la obsesión; la actuación del profesor es perfecta y el ritmo es sofocante.", "Whiplash", "Drama", 9, "positiva", "nativo"),
]
_STOP = set("de la el que en y a un una los las del me mi con por para es al lo se su sobre opina gente pelicula peliculas "
            "serie series cine recomiendame dame quiero muy bien cual sugieres sin no sea hora abre ver algo como final pasa cuentame".split())


def _tokens(s):
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")
    return [t[:5] for t in re.findall(r"[a-z0-9]+", s) if t not in _STOP and len(t) > 2]


def buscar_chunks(pregunta, top_k=5):
    if "sorpr" in pregunta.lower():
        return [dict(c, score=0.5) for c in random.sample(_CORPUS, top_k)]
    q = _tokens(pregunta)
    if not q:
        return []
    out = []
    for c in _CORPUS:
        doc = set(_tokens(f"{c['texto']} {c['titulo_obra']} {c['genero_principal']}"))
        hits = sum(1 for t in q if t in doc)
        if hits:
            out.append(dict(c, score=round(hits / len(q), 3)))
    return sorted(out, key=lambda c: -c["score"])[:top_k]


def _norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


_GENEROS = {"Terror": ["terror", "miedo", "susto"], "Comedia": ["comedia", "comedias", "gracios", "reir"],
            "Drama": ["drama", "dramas"], "Romance": ["romance", "romantic"], "Acción": ["accion"],
            "Ciencia ficción": ["ciencia ficcion", "espacial"], "Animación": ["animacion"], "Fantasía": ["fantasia"]}


def clasificar(texto):
    t = _norm(texto)
    if cfg.LINEA == "B":
        if any(w in t for w in ["critic", "negativ", "peor", "defecto", "flojo", "aburrid", "decepcion", "mal "]):
            return {"etiqueta": "negativa", "confianza": 0.5}
        if any(w in t for w in ["elogi", "bien valorad", "mejor", "genial", "recomiend", "positiv"]):
            return {"etiqueta": "positiva", "confianza": 0.5}
    if cfg.LINEA == "A":
        for gen, palabras in _GENEROS.items():
            if any(p in t for p in palabras):
                return {"etiqueta": gen, "confianza": 0.5}
    return {"etiqueta": None, "confianza": 0.0}
