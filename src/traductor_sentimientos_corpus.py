import gc
import os
import re
import time
from pathlib import Path

# Windows: oculta el aviso de symlinks de la caché de Hugging Face
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline
)
from transformers.utils import is_sentencepiece_available

#Archivo que utilizara la clase (en Proyecto_POS-Tagging-Resenas/data/processed):
#corpus_movies_3.csv          (generado por generador_corpus_review.py)
#Archivo generado (en Proyecto_POS-Tagging-Resenas/data/processed):
#corpus_movies_3_es.csv       (corpus traducido + columnas de sentimiento)

#Dependencias: pip install transformers torch sentencepiece sacremoses pandas

# -------------------------------------------------------------
# RUTAS DEL PROYECTO
# -------------------------------------------------------------
NOMBRE_PROYECTO = "Proyecto_POS-Tagging-Resenas"


def buscar_raiz_proyecto(nombre=NOMBRE_PROYECTO):
    # Busca la carpeta del proyecto subiendo desde la ubicación de este
    # archivo y desde la carpeta actual; así funciona aunque el script
    # se ejecute desde otra carpeta (o desde un notebook, sin __file__).
    try:
        inicios = [Path(__file__).resolve().parent, Path.cwd()]
    except NameError:
        inicios = [Path.cwd()]

    for inicio in inicios:
        for carpeta in [inicio, *inicio.parents]:
            if carpeta.name == nombre:
                return carpeta
            if (carpeta / nombre).is_dir():
                return carpeta / nombre

    raise FileNotFoundError(
        f"No se encontró la carpeta '{nombre}'. Ejecute el script "
        f"dentro del proyecto o junto a esa carpeta."
    )


# =============================================================
# CLASE TraductorMarian
# =============================================================
# Traductor Helsinki-NLP/opus-mt (MarianMT) que se usa igual que
# pipeline("translation", ...):
#
#     traductor("Hola", max_length=200)[0]["translation_text"]
#
# Se carga con AutoTokenizer + AutoModelForSeq2SeqLM porque las
# versiones 5.x de transformers ya no incluyen la tarea "translation"
# en pipeline(); así el código funciona con transformers 4.x y 5.x.
# =============================================================
class TraductorMarian:

    def __init__(self, modelo, dispositivo="cpu"):
        self.modelo_nombre = modelo
        self.dispositivo = dispositivo

        # El tokenizador de MarianMT necesita sentencepiece; sin él,
        # AutoTokenizer falla con "Unrecognized configuration class
        # MarianConfig".
        if not is_sentencepiece_available():
            raise ImportError(
                "Falta la librería 'sentencepiece', necesaria para los "
                "modelos Helsinki-NLP/opus-mt. Instálela con:\n"
                "    pip install sentencepiece sacremoses\n"
                "y vuelva a ejecutar el script (reinicie el kernel si usa "
                "un notebook)."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(modelo)
        self.modelo = (
            AutoModelForSeq2SeqLM
            .from_pretrained(modelo)
            .to(dispositivo)
            .eval()
        )

    def __call__(self, textos, max_length=200, num_beams=4):
        if isinstance(textos, str):
            textos = [textos]

        entradas = self.tokenizer(
            list(textos),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.dispositivo)

        with torch.no_grad():
            salidas = self.modelo.generate(
                **entradas,
                max_length=max_length,
                num_beams=num_beams
            )

        traducciones = self.tokenizer.batch_decode(
            salidas,
            skip_special_tokens=True
        )

        return [{"translation_text": t} for t in traducciones]


# =============================================================
# CLASE Traductor_Sentimientos_Corpus - DESCRIPCION DE LOS METODOS
# =============================================================
# __init__                     : Guarda la ruta del corpus, el tamaño de lote, max_length y elige GPU/CPU.
# cargar_corpus                : Lee corpus_movies_3.csv (opcional: solo las primeras n_filas para pruebas).
# cargar_traductores           : Carga los traductores ES->EN y EN->ES (Helsinki-NLP/opus-mt, MarianMT).
# probar_traductor             : Traduce unas frases de ejemplo ES->EN y EN->ES para verificar los modelos.
# traducir_review_summary      : Traduce review_summary EN->ES por lotes y crea review_summary_es.
# traducir_plot_summary        : Traduce plot_summary EN->ES solo sobre valores únicos y crea plot_summary_es.
# liberar_traductores          : Libera de memoria los traductores antes de cargar los modelos de sentimiento.
# cargar_modelos_sentimiento   : Carga nlptown (multilingüe, 1-5 estrellas) y BETO (español, POS/NEG/NEU).
# probar_sentimientos          : Imprime la tabla Texto / Multi / BETO con frases de ejemplo.
# analizar_sentimientos        : Aplica ambos modelos a review_summary_es y crea las columnas de sentimiento.
# resumen_sentimientos         : Muestra la distribución de cada modelo, la tabla cruzada y ejemplos.
# guardar_corpus               : Quita saltos de línea, crea la carpeta de salida y guarda el CSV.
# _traducir_lista              : Traduce una lista de textos por lotes (ordenados por longitud) con progreso.
# _clasificar_lista            : Clasifica una lista de textos por lotes con un pipeline de sentimiento y progreso.
# _corpus_o_error              : Devuelve el corpus o lanza un error si todavía no se ha cargado.
# =============================================================


class Traductor_Sentimientos_Corpus:
    # Modelos de traducción (Helsinki-NLP/opus-mt, MarianMT)
    MODELO_ES_EN = "Helsinki-NLP/opus-mt-es-en"
    MODELO_EN_ES = "Helsinki-NLP/opus-mt-en-es"

    # Modelos de sentimiento
    MODELO_SENT_MULTI = "nlptown/bert-base-multilingual-uncased-sentiment"
    MODELO_SENT_BETO = "finiteautomata/beto-sentiment-analysis"

    # Columna original -> columna traducida
    COLUMNAS_TRADUCIR = {
        "review_summary": "review_summary_es",
        "plot_summary": "plot_summary_es"
    }

    # Columna sobre la que se analiza el sentimiento
    COLUMNA_SENTIMIENTO = "review_summary_es"

    # Columnas nuevas de sentimiento
    COL_MULTI_ESTRELLAS = "sent_multi_estrellas"
    COL_MULTI_SCORE = "sent_multi_score"
    COL_BETO_LABEL = "sent_beto_label"
    COL_BETO_SCORE = "sent_beto_score"

    TEXTOS_PRUEBA_ES = [
        "El procesamiento del lenguaje natural permite a las maquinas entender el idioma humano.",
        "Costa Rica es un pais centroamericano conocido por su biodiversidad.",
        "Los modelos Transformer revolucionaron la inteligencia artificial en 2017.",
        "El Colegio Universitario de Cartago ofrece carreras tecnicas de alta calidad."
    ]

    TEXTOS_PRUEBA_EN = [
        "One of the best movies I have ever seen, the acting is superb.",
        "A boring and predictable plot with terrible dialogue."
    ]

    TEXTOS_PRUEBA_SENTIMIENTO = [
        "Una obra maestra, la mejor pelicula del año.",
        "La pelicula es aburrida y demasiado larga.",
        "Es una pelicula normal, ni buena ni mala.",
        "Los actores son excelentes pero el guion es muy flojo."
    ]

    def __init__(
            self,
            ruta_entrada,
            tamano_lote: int = 32,
            max_length: int = 200,
            dispositivo: str = None
    ):
        self.ruta_entrada = ruta_entrada
        self.tamano_lote = tamano_lote
        self.max_length = max_length

        # GPU si está disponible; si no, CPU
        if dispositivo is None:
            dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.dispositivo = dispositivo

        self.df_corpus = None
        self.traductor_es_en = None
        self.traductor_en_es = None
        self.sentimiento_multi = None
        self.sentimiento_beto = None
        self.tiempos = {}

        print(f"[init] dispositivo: {self.dispositivo}")

    # ---------------------------------------------------------
    # CARGAR CORPUS
    # ---------------------------------------------------------
    def cargar_corpus(self, n_filas: int = None):

        self.df_corpus = pd.read_csv(
            self.ruta_entrada,
            dtype=str,
            encoding="utf-8-sig",
            nrows=n_filas
        )

        print(
            f"[cargar_corpus] {self.ruta_entrada}: "
            f"{len(self.df_corpus):,} filas"
        )

        return self

    # ---------------------------------------------------------
    # CARGAR TRADUCTORES
    # ---------------------------------------------------------
    def cargar_traductores(self, cargar_es_en: bool = True):

        # ES -> EN solo se usa para la prueba; el corpus se traduce EN -> ES
        if cargar_es_en:
            print("Cargando traductor ES -> EN...")
            self.traductor_es_en = TraductorMarian(
                self.MODELO_ES_EN,
                self.dispositivo
            )
            print("Traductor ES->EN listo.")

        print("Cargando traductor EN -> ES...")
        self.traductor_en_es = TraductorMarian(
            self.MODELO_EN_ES,
            self.dispositivo
        )
        print("Traductor EN->ES listo.")

        return self

    # ---------------------------------------------------------
    # PROBAR TRADUCTOR
    # ---------------------------------------------------------
    def probar_traductor(self, textos_es=None, textos_en=None):

        if self.traductor_en_es is None:
            raise RuntimeError("Primero ejecute cargar_traductores().")

        textos_es = textos_es or self.TEXTOS_PRUEBA_ES
        textos_en = textos_en or self.TEXTOS_PRUEBA_EN

        if self.traductor_es_en is not None:
            print("\nTRADUCCION ES -> EN (MarianMT local)")
            print("=" * 60)

            for texto in textos_es:
                traduccion = self.traductor_es_en(
                    texto,
                    max_length=self.max_length
                )[0]["translation_text"]
                print(f"\nES: {texto}")
                print(f"EN: {traduccion}")

        print("\nTRADUCCION EN -> ES (MarianMT local)")
        print("=" * 60)

        for texto in textos_en:
            traduccion = self.traductor_en_es(
                texto,
                max_length=self.max_length
            )[0]["translation_text"]
            print(f"\nEN: {texto}")
            print(f"ES: {traduccion}")

        print()

        return self

    # ---------------------------------------------------------
    # TRADUCIR review_summary
    # ---------------------------------------------------------
    def traducir_review_summary(self):

        df = self._corpus_o_error()
        origen = "review_summary"
        destino = self.COLUMNAS_TRADUCIR[origen]

        textos = df[origen].fillna("").tolist()

        inicio = time.time()
        df[destino] = self._traducir_lista(textos, etiqueta=origen)
        self.tiempos[destino] = time.time() - inicio

        print(
            f"[traducir_review_summary] {len(textos):,} textos -> "
            f"columna '{destino}' ({self.tiempos[destino]:.1f} s)"
        )

        return self

    # ---------------------------------------------------------
    # TRADUCIR plot_summary (solo valores únicos)
    # ---------------------------------------------------------
    def traducir_plot_summary(self):

        df = self._corpus_o_error()
        origen = "plot_summary"
        destino = self.COLUMNAS_TRADUCIR[origen]

        # plot_summary se repite en todas las reseñas de una película,
        # así que se traduce cada valor distinto una sola vez.
        unicos = df[origen].dropna().unique().tolist()

        print(
            f"[traducir_plot_summary] {len(df):,} filas, "
            f"{len(unicos):,} valores únicos a traducir"
        )

        inicio = time.time()
        traducidos = self._traducir_lista(unicos, etiqueta=origen)
        df[destino] = df[origen].map(dict(zip(unicos, traducidos)))
        self.tiempos[destino] = time.time() - inicio

        print(
            f"[traducir_plot_summary] columna '{destino}' creada "
            f"({self.tiempos[destino]:.1f} s)"
        )

        return self

    # ---------------------------------------------------------
    # LIBERAR TRADUCTORES
    # ---------------------------------------------------------
    def liberar_traductores(self):

        self.traductor_es_en = None
        self.traductor_en_es = None
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[liberar_traductores] memoria de traductores liberada")

        return self

    # ---------------------------------------------------------
    # CARGAR MODELOS DE SENTIMIENTO
    # ---------------------------------------------------------
    def cargar_modelos_sentimiento(self):

        dispositivo = 0 if self.dispositivo == "cuda" else -1

        print("Cargando modelo multilingue de sentimientos...")
        self.sentimiento_multi = pipeline(
            "sentiment-analysis",
            model=self.MODELO_SENT_MULTI,
            device=dispositivo
        )
        print("Modelo multilingue listo.")

        print("Cargando BETO sentiment (espanol)...")
        self.sentimiento_beto = pipeline(
            "sentiment-analysis",
            model=self.MODELO_SENT_BETO,
            device=dispositivo
        )
        print("BETO listo.")

        return self

    # ---------------------------------------------------------
    # PROBAR SENTIMIENTOS
    # ---------------------------------------------------------
    def probar_sentimientos(self, textos_sentimiento=None):

        if self.sentimiento_multi is None or self.sentimiento_beto is None:
            raise RuntimeError("Primero ejecute cargar_modelos_sentimiento().")

        textos_sentimiento = (
            textos_sentimiento or self.TEXTOS_PRUEBA_SENTIMIENTO
        )

        print(f"\n{'Texto':<55} {'Multi':<12} {'BETO'}")
        print("-" * 80)

        for texto in textos_sentimiento:
            res_multi = self.sentimiento_multi(texto, truncation=True)[0]
            res_beto = self.sentimiento_beto(texto, truncation=True)[0]

            estrellas = res_multi["label"]
            beto_label = f"{res_beto['label']} ({res_beto['score']:.2f})"
            texto_corto = texto[:52] + "..." if len(texto) > 55 else texto

            print(f"{texto_corto:<55} {estrellas:<12} {beto_label}")

        print()

        return self

    # ---------------------------------------------------------
    # ANALIZAR SENTIMIENTOS (sobre review_summary_es)
    # ---------------------------------------------------------
    def analizar_sentimientos(self):

        df = self._corpus_o_error()
        columna = self.COLUMNA_SENTIMIENTO

        if columna not in df.columns:
            raise RuntimeError(
                f"No existe la columna '{columna}'. "
                f"Primero ejecute traducir_review_summary()."
            )

        if self.sentimiento_multi is None or self.sentimiento_beto is None:
            raise RuntimeError("Primero ejecute cargar_modelos_sentimiento().")

        textos = df[columna].fillna("").tolist()

        # Modelo multilingüe: "1 star" ... "5 stars" -> número 1..5
        inicio = time.time()
        res_multi = self._clasificar_lista(
            self.sentimiento_multi, textos, etiqueta="multi"
        )
        df[self.COL_MULTI_ESTRELLAS] = [
            int(re.match(r"\d", r["label"]).group()) for r in res_multi
        ]
        df[self.COL_MULTI_SCORE] = [round(r["score"], 4) for r in res_multi]
        self.tiempos["sent_multi"] = time.time() - inicio

        # BETO: POS / NEG / NEU
        inicio = time.time()
        res_beto = self._clasificar_lista(
            self.sentimiento_beto, textos, etiqueta="beto"
        )
        df[self.COL_BETO_LABEL] = [r["label"] for r in res_beto]
        df[self.COL_BETO_SCORE] = [round(r["score"], 4) for r in res_beto]
        self.tiempos["sent_beto"] = time.time() - inicio

        print(
            f"[analizar_sentimientos] {len(textos):,} textos de '{columna}' "
            f"(multi: {self.tiempos['sent_multi']:.1f} s, "
            f"beto: {self.tiempos['sent_beto']:.1f} s)"
        )

        return self

    # ---------------------------------------------------------
    # RESUMEN DE SENTIMIENTOS
    # ---------------------------------------------------------
    def resumen_sentimientos(self, n_ejemplos: int = 5):

        df = self._corpus_o_error()

        if self.COL_BETO_LABEL not in df.columns:
            raise RuntimeError("Primero ejecute analizar_sentimientos().")

        print("\n=== SENTIMIENTO: MODELO MULTILINGUE (estrellas) ===")
        print(
            df[self.COL_MULTI_ESTRELLAS]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\n=== SENTIMIENTO: BETO (POS/NEG/NEU) ===")
        print(df[self.COL_BETO_LABEL].value_counts().to_string())

        print("\n=== TABLA CRUZADA: estrellas (multi) vs BETO ===")
        print(
            pd.crosstab(
                df[self.COL_MULTI_ESTRELLAS],
                df[self.COL_BETO_LABEL]
            ).to_string()
        )

        # Si existe rating (1-10 de IMDB), se compara con las estrellas
        if "rating" in df.columns:
            rating = pd.to_numeric(df["rating"], errors="coerce")
            print("\n=== RATING IMDB promedio por estrellas (multi) ===")
            print(
                rating.groupby(df[self.COL_MULTI_ESTRELLAS])
                .mean()
                .round(2)
                .to_string()
            )

        print(f"\n=== EJEMPLOS ({n_ejemplos}) ===")
        columnas = [
            "review_summary",
            self.COLUMNA_SENTIMIENTO,
            self.COL_MULTI_ESTRELLAS,
            self.COL_BETO_LABEL
        ]
        with pd.option_context(
                "display.max_colwidth", 60,
                "display.width", 200
        ):
            print(df[columnas].head(n_ejemplos).to_string(index=False))

        print()

        return self

    # ---------------------------------------------------------
    # GUARDAR CORPUS
    # ---------------------------------------------------------
    def guardar_corpus(
            self,
            ruta_salida="corpus_movies_3_es.csv"
    ):

        df = self._corpus_o_error().copy()

        # Se crea la carpeta de salida si no existe
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)

        for col in df.columns:

            if pd.api.types.is_string_dtype(df[col]):
                df[col] = (
                    df[col]
                    .str.replace(
                        r"[\r\n]+",
                        " ",
                        regex=True
                    )
                )

        df.to_csv(
            ruta_salida,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"[guardar_corpus] "
            f"{ruta_salida} ({len(df):,} filas, {len(df.columns)} columnas)"
        )

        return ruta_salida

    # ---------------------------------------------------------
    # TRADUCIR LISTA POR LOTES
    # ---------------------------------------------------------
    def _traducir_lista(self, textos, etiqueta=""):

        if self.traductor_en_es is None:
            raise RuntimeError("Primero ejecute cargar_traductores().")

        total = len(textos)
        resultado = [""] * total

        # Se ordena por longitud para que cada lote tenga textos
        # parecidos (menos relleno -> más rápido) y luego se
        # devuelve cada traducción a su posición original.
        orden = sorted(range(total), key=lambda i: len(textos[i]))

        inicio = time.time()
        n_lotes = (total + self.tamano_lote - 1) // self.tamano_lote
        aviso = max(1, n_lotes // 20)  # ~cada 5 %

        for n, desde in enumerate(range(0, total, self.tamano_lote), start=1):
            indices = orden[desde:desde + self.tamano_lote]
            lote = [textos[i] for i in indices]

            # Los textos vacíos no se envían al modelo
            con_texto = [k for k, t in enumerate(lote) if t.strip()]
            if con_texto:
                traducciones = self.traductor_en_es(
                    [lote[k] for k in con_texto],
                    max_length=self.max_length
                )
                for k, tr in zip(con_texto, traducciones):
                    resultado[indices[k]] = tr["translation_text"]

            if n % aviso == 0 or n == n_lotes:
                hechos = min(desde + self.tamano_lote, total)
                transcurrido = time.time() - inicio
                print(
                    f"  [{etiqueta}] {hechos:,}/{total:,} "
                    f"({hechos / total:.0%}) - {transcurrido:.0f} s"
                )

        return resultado

    # ---------------------------------------------------------
    # CLASIFICAR LISTA POR LOTES (sentimiento)
    # ---------------------------------------------------------
    def _clasificar_lista(self, modelo, textos, etiqueta=""):

        total = len(textos)
        resultado = []
        inicio = time.time()
        n_lotes = (total + self.tamano_lote - 1) // self.tamano_lote
        aviso = max(1, n_lotes // 20)  # ~cada 5 %

        for n, desde in enumerate(range(0, total, self.tamano_lote), start=1):
            lote = textos[desde:desde + self.tamano_lote]
            resultado.extend(
                modelo(
                    lote,
                    batch_size=self.tamano_lote,
                    truncation=True
                )
            )

            if n % aviso == 0 or n == n_lotes:
                hechos = min(desde + self.tamano_lote, total)
                transcurrido = time.time() - inicio
                print(
                    f"  [sentimiento {etiqueta}] {hechos:,}/{total:,} "
                    f"({hechos / total:.0%}) - {transcurrido:.0f} s"
                )

        return resultado

    # ---------------------------------------------------------
    # VALIDAR CORPUS
    # ---------------------------------------------------------
    def _corpus_o_error(self):

        if self.df_corpus is None:
            raise RuntimeError(
                "Primero ejecute cargar_corpus()."
            )

        return self.df_corpus


# -------------------------------------------------------------
# EJECUCION (fuera de la clase, sin indentación)
# -------------------------------------------------------------
if __name__ == "__main__":
    RAIZ = buscar_raiz_proyecto()
    CARPETA_PROCESSED = RAIZ / "data" / "processed"

    print(f"[rutas] entrada: {CARPETA_PROCESSED / 'corpus_movies_3.csv'}")
    print(f"[rutas] salida:  {CARPETA_PROCESSED / 'corpus_movies_3_es.csv'}")

    # Para una prueba rápida: .cargar_corpus(n_filas=200)
    procesador = Traductor_Sentimientos_Corpus(
        CARPETA_PROCESSED / "corpus_movies_3.csv",
        tamano_lote=32,
        max_length=200
    )

    (
        procesador
        .cargar_corpus()
        .cargar_traductores()
        .probar_traductor()
        .traducir_review_summary()
        .traducir_plot_summary()
        .liberar_traductores()
        .cargar_modelos_sentimiento()
        .probar_sentimientos()
        .analizar_sentimientos()
        .resumen_sentimientos()
    )

    procesador.guardar_corpus(
        CARPETA_PROCESSED / "corpus_movies_3_es.csv"
    )

