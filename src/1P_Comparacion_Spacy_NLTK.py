"""
Comparación NLP: NLTK vs spaCy

Archivo que utilizara la clase (en Proyecto_POS-Tagging-Resenas/data/processed):
corpus_movies_3_es.csv        (generado por traductor_sentimientos_corpus.py,
                               contiene la columna review_summary_es)

Archivo generado (en Proyecto_POS-Tagging-Resenas/data/results):
comparacion_spacy_nltk.csv

Una fila por reseña. Se mantienen TODAS las columnas de corpus_movies_3_es.csv
(en su mismo orden) y a la derecha se agregan las columnas generadas por
NLTK y spaCy.

Dependencias:
    pip install nltk spacy pandas tqdm
    python -m spacy download es_core_news_md
"""

import csv
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import nltk
import spacy
from tqdm.auto import tqdm

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, cess_esp, conll2002
from nltk.stem import SnowballStemmer
from nltk.tag import (
    DefaultTagger,
    UnigramTagger,
    BigramTagger,
    TrigramTagger,
    ClassifierBasedTagger,
)
from nltk.classify import NaiveBayesClassifier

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
# CLASE Comparador_NLTK_spaCy - DESCRIPCION DE LOS METODOS
# =============================================================
# cargar_recursos_nltk   : Descarga los recursos de NLTK (punkt, stopwords, cess_esp, conll2002)
#                          y prepara stopwords y stemmer en español.
# entrenar_pos_nltk      : Entrena el POS Tagger de NLTK (Trigram -> Bigram -> Unigram -> Default)
#                          con cess_esp, usando etiquetas universales (NOUN, VERB, ...).
# entrenar_ner_nltk      : Entrena un NER en español con CoNLL-2002 (PER, LOC, ORG, MISC).
# cargar_spacy           : Carga el modelo de spaCy (es_core_news_md por defecto).
# cargar_corpus          : Lee corpus_movies_3_es.csv (opcional: solo las primeras n_filas para pruebas).
# comparar               : Procesa review_summary_es con NLTK y spaCy (spaCy por lotes con nlp.pipe)
#                          y crea las columnas nuevas a la derecha de las originales.
# resumen_comparacion    : Muestra métricas generales de la comparación.
# guardar_resultados     : Crea la carpeta de salida y guarda el CSV.
#
# procesar_nltk          : Tokens, POS, entidades, lemas (stems) y texto lematizado con NLTK.
# procesar_spacy_doc     : Lo mismo a partir de un Doc de spaCy.
# _entidades_nltk        : Convierte las etiquetas IOB del NER de NLTK en [(texto, tipo)].
# _features_ner          : Rasgos de cada token para el NER de NLTK.
# _columnas_entidades    : Da formato a las entidades para el CSV (común a NLTK y spaCy).
# _texto_valido          : Indica si un texto tiene contenido (descarta vacíos / NaN).
# _corpus_o_error        : Verifica que el corpus esté cargado.
# =============================================================
class Comparador_NLTK_spaCy:

    SPACY_MODEL = "es_core_news_md"

    COLUMNA_TEXTO = "review_summary_es"

    SIN_ENTIDADES = "sin entidades"

    RECURSOS_NLTK = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "cess_esp",
        "conll2002",  # corpus en español con entidades (PER, LOC, ORG, MISC) para el NER de NLTK
    ]

    # Etiquetas EAGLES de cess_esp -> etiquetas universales (como spaCy)
    MAPA_POS = {
        "n": "NOUN",
        "a": "ADJ",
        "v": "VERB",
        "r": "ADV",
        "d": "DET",
        "p": "PRON",
        "s": "ADP",
        "c": "CONJ",
        "i": "INTJ",
        "z": "NUM",
        "f": "PUNCT",
    }

    # Tokens tras los cuales empieza una oración (para el NER de NLTK)
    INICIO_ORACION = {".", "!", "?", "'", '"', "(", "|", ":", "¡", "¿", "...", "-"}

    # Valores que se consideran texto vacío
    VALORES_VACIOS = {"", "nan", "none", "null", "<na>"}

    def __init__(
            self,
            ruta_entrada,
            columna_texto: str = None,
            modelo_spacy: str = None,
            tamano_lote: int = 64
    ):
        self.ruta_entrada = ruta_entrada
        self.columna_texto = columna_texto or self.COLUMNA_TEXTO
        self.modelo_spacy = modelo_spacy or self.SPACY_MODEL
        self.tamano_lote = tamano_lote

        self.df_corpus = None
        self.df_resultado = None

        self.stop_es = None
        self.stemmer = None
        self.nltk_tagger = None
        self.nltk_ner = None
        self._comunes_minuscula = None
        self.nlp = None

        self.tiempos = {}

    # ---------------------------------------------------------
    # RECURSOS NLTK
    # ---------------------------------------------------------
    def cargar_recursos_nltk(self):

        print("Descargando recursos NLTK...")
        for recurso in self.RECURSOS_NLTK:
            # quiet=True oculta los mensajes, pero si la descarga falla
            # (sin internet, proxy...) se avisa en lugar de fallar más adelante.
            if not nltk.download(recurso, quiet=True):
                print(f"  AVISO: no se pudo descargar '{recurso}' de NLTK.")

        self.stop_es = set(stopwords.words("spanish"))
        self.stemmer = SnowballStemmer("spanish")

        return self

    # ---------------------------------------------------------
    # POS TAGGER NLTK
    # ---------------------------------------------------------
    @classmethod
    def simplificar_tag(cls, tag):

        tag = tag.lower()

        if tag.startswith("np"):
            return "PROPN"

        return cls.MAPA_POS.get(tag[0], "X")

    def entrenar_pos_nltk(self):

        print("Entrenando POS Tagger NLTK...")
        inicio = time.time()

        sents = [
            [
                (w, self.simplificar_tag(t))
                for w, t in sent
                # '*0*' es el sujeto elíptico de cess_esp: no es una palabra real
                if t and w != "*0*"
            ]
            for sent in cess_esp.tagged_sents()
        ]

        default = DefaultTagger("NOUN")
        uni = UnigramTagger(sents, backoff=default)
        bi = BigramTagger(sents, backoff=uni)
        self.nltk_tagger = TrigramTagger(sents, backoff=bi)

        self.tiempos["entrenar_pos_nltk"] = time.time() - inicio
        return self

    # ---------------------------------------------------------
    # NER NLTK (entrenado en español con CoNLL-2002)
    # ---------------------------------------------------------
    # nltk.ne_chunk() solo funciona en inglés, por eso salía siempre [].
    # Aquí se entrena un reconocedor de entidades en español con el corpus
    # CoNLL-2002 (noticias en español etiquetadas con PER, LOC, ORG, MISC).
    # Usa las mismas etiquetas que spaCy, así las dos columnas se pueden comparar.
    def entrenar_ner_nltk(self):

        if self.stop_es is None:
            raise RuntimeError("Primero ejecute cargar_recursos_nltk().")

        print("Entrenando NER NLTK (CoNLL-2002 español)...")
        inicio = time.time()

        conll_train = conll2002.iob_sents("esp.train")

        # Palabras que en el corpus aparecen normalmente en minúscula: si van en
        # mayúscula al inicio de una oración, casi nunca son entidades.
        self._comunes_minuscula = Counter(
            w.lower()
            for sent in conll_train
            for w, _, _ in sent
            if w.islower()
        )

        self.nltk_ner = ClassifierBasedTagger(
            train=[[(w, iob) for w, _, iob in sent] for sent in conll_train],
            feature_detector=self._features_ner,
            classifier_builder=NaiveBayesClassifier.train,
        )

        self.tiempos["entrenar_ner_nltk"] = time.time() - inicio
        return self

    @staticmethod
    def _forma(w):
        if re.fullmatch(r"\d+", w):
            return "num"
        if w.isupper():
            return "MAY"
        if w[:1].isupper():
            return "Cap"
        if w.islower():
            return "min"
        return "otro"

    def _features_ner(self, tokens, i, history):
        w = tokens[i]
        prev = tokens[i - 1] if i > 0 else "<INI>"
        nxt = tokens[i + 1] if i < len(tokens) - 1 else "<FIN>"
        inicio = i == 0 or prev in self.INICIO_ORACION
        comun = self._comunes_minuscula[w.lower()] >= 3
        return {
            "w": w.lower(),
            "forma": self._forma(w),
            "suf3": w[-3:].lower(),
            "pre3": w[:3].lower(),
            "prev": prev.lower(),
            "prev_forma": self._forma(prev),
            "next": nxt.lower(),
            "next_forma": self._forma(nxt),
            "prev_iob": history[i - 1] if i > 0 else "<INI>",
            "inicio": inicio,
            "comun_en_minuscula": comun,
            "inicio_y_comun": inicio and comun,
        }

    def _entidades_nltk(self, tokens):
        """Convierte las etiquetas IOB (B-PER, I-PER, O...) en una lista
        [(texto_entidad, tipo)], igual que doc.ents de spaCy."""
        if not tokens:
            return []

        entidades, actual, tipo = [], [], None

        def cerrar():
            if actual:
                # Se descartan:
                #  - entidades formadas solo por stopwords (ej. 'Fui', 'Esta')
                #  - entidades sin ninguna palabra en mayúscula (ej. 'cae', '1990s'):
                #    en español los nombres propios empiezan con mayúscula
                if (
                    not all(t.lower() in self.stop_es for t in actual)
                    and any(t[:1].isupper() for t in actual)
                ):
                    entidades.append((" ".join(actual), tipo))

        for tok, iob in self.nltk_ner.tag(tokens):
            if iob.startswith("B-") or (iob.startswith("I-") and iob[2:] != tipo):
                cerrar()
                actual, tipo = [tok], iob[2:]
            elif iob.startswith("I-"):
                actual.append(tok)
            else:
                cerrar()
                actual, tipo = [], None
        cerrar()
        return entidades

    # ---------------------------------------------------------
    # MODELO SPACY
    # ---------------------------------------------------------
    def cargar_spacy(self):

        print(f"Cargando modelo spaCy ({self.modelo_spacy})...")
        try:
            # El parser (dependencias) no se usa en ninguna columna:
            # se desactiva para que el procesamiento sea más rápido.
            self.nlp = spacy.load(self.modelo_spacy, disable=["parser"])
        except OSError:
            raise OSError(
                f"No está instalado el modelo '{self.modelo_spacy}'. Ejecute:\n"
                f"    python -m spacy download {self.modelo_spacy}"
            )

        print(f"  componentes activos: {self.nlp.pipe_names}")
        return self

    # ---------------------------------------------------------
    # CARGAR CORPUS
    # ---------------------------------------------------------
    def cargar_corpus(self, n_filas: int = None):

        self.df_corpus = pd.read_csv(
            self.ruta_entrada,
            encoding="utf-8-sig",
            dtype=str,              # mantiene los valores tal como vienen (ej. rating "7.0")
            keep_default_na=False,  # no convierte textos vacíos en NaN
            nrows=n_filas,
        )

        if self.columna_texto not in self.df_corpus.columns:
            raise ValueError(
                f"No existe {self.columna_texto}. "
                f"Columnas: {list(self.df_corpus.columns)}"
            )

        vacios = (~self.df_corpus[self.columna_texto].map(self._texto_valido)).sum()

        print(
            f"[cargar_corpus] {self.ruta_entrada}: "
            f"{len(self.df_corpus):,} filas "
            f"({vacios:,} con '{self.columna_texto}' vacío)"
        )

        return self

    # ---------------------------------------------------------
    # NLTK
    # ---------------------------------------------------------
    def procesar_nltk(self, texto):

        if not texto:
            tokens = []
        else:
            tokens = word_tokenize(texto, language="spanish")

        pos_tags = self.nltk_tagger.tag(tokens) if tokens else []

        tokens_validos = [
            (tok, pos)
            for tok, pos in pos_tags
            if tok.lower() not in self.stop_es
            and pos != "PUNCT"
            and any(c.isalnum() for c in tok)
        ]

        tokens_minusculas = [t.lower() for t, _ in tokens_validos]

        lemas = [self.stemmer.stem(t) for t in tokens_minusculas]

        return {
            "tokens": tokens,
            "pos_tags": pos_tags,
            "entidades": self._entidades_nltk(tokens),
            "lemas": lemas,
            "texto_lematizado": " ".join(lemas),
        }

    # ---------------------------------------------------------
    # SPACY
    # ---------------------------------------------------------
    @staticmethod
    def procesar_spacy_doc(doc):

        tokens = [t.text for t in doc]

        pos_tags = [(t.text, t.pos_) for t in doc]

        entidades = [(ent.text, ent.label_) for ent in doc.ents]

        tokens_validos = [
            t
            for t in doc
            if not t.is_stop
            and not t.is_punct
            and not t.is_space
        ]

        lemas = [t.lemma_.lower() for t in tokens_validos]

        return {
            "tokens": tokens,
            "pos_tags": pos_tags,
            "entidades": entidades,
            "lemas": lemas,
            "texto_lematizado": " ".join(lemas),
        }

    # ---------------------------------------------------------
    # COMPARACION
    # ---------------------------------------------------------
    def comparar(self):

        df = self._corpus_o_error()

        if self.nltk_tagger is None or self.nltk_ner is None:
            raise RuntimeError(
                "Primero ejecute cargar_recursos_nltk(), entrenar_pos_nltk() "
                "y entrenar_ner_nltk()."
            )
        if self.nlp is None:
            raise RuntimeError("Primero ejecute cargar_spacy().")

        inicio = time.time()

        # Textos limpios: vacíos / NaN -> "" (se procesan como reseña sin tokens)
        textos = [
            str(t).strip() if self._texto_valido(t) else ""
            for t in df[self.columna_texto]
        ]

        # spaCy procesa por lotes con nlp.pipe (mucho más rápido que nlp(texto)
        # fila por fila). Devuelve los Doc en el mismo orden que los textos.
        docs = self.nlp.pipe(textos, batch_size=self.tamano_lote)

        nuevas_columnas = []

        for texto, doc in tqdm(
            zip(textos, docs),
            total=len(textos),
            desc="Comparando"
        ):

            nltk_result = self.procesar_nltk(texto)
            spacy_result = self.procesar_spacy_doc(doc)

            # Solo las columnas NUEVAS: las originales ya están en df
            nuevas_columnas.append({

                # NLTK
                "tokens_nltk": str(nltk_result["tokens"]),
                "pos_tags_nltk": str(nltk_result["pos_tags"]),
                # entidades_nltk, organizaciones_nltk
                **self._columnas_entidades(nltk_result["entidades"], "nltk"),
                "lemas_nltk": str(nltk_result["lemas"]),
                "texto_lematizado_nltk": nltk_result["texto_lematizado"],

                # spaCy
                "tokens_spacy": str(spacy_result["tokens"]),
                "pos_tags_spacy": str(spacy_result["pos_tags"]),
                # entidades_spacy, organizaciones_spacy
                **self._columnas_entidades(spacy_result["entidades"], "spacy"),
                "lemas_spacy": str(spacy_result["lemas"]),
                "texto_lematizado_spacy": spacy_result["texto_lematizado"],

                # Métricas
                "cantidad_tokens_nltk": len(nltk_result["tokens"]),
                "cantidad_tokens_spacy": len(spacy_result["tokens"]),
                "coincidencia_tokens": nltk_result["tokens"] == spacy_result["tokens"],

                # Entidades que encontraron las DOS librerías (mismo texto y tipo)
                "entidades_en_comun": self._entidades_en_comun(
                    nltk_result["entidades"], spacy_result["entidades"]
                ),
            })

        # UNIR: columnas originales + columnas nuevas a la derecha
        nuevas_df = pd.DataFrame(nuevas_columnas, index=df.index)

        # Si alguna columna nueva ya existía en el CSV (por una ejecución anterior),
        # se reemplaza por la recién calculada en lugar de duplicarse.
        base = df.drop(columns=[c for c in nuevas_df.columns if c in df.columns])

        self.df_resultado = pd.concat([base, nuevas_df], axis=1)

        self.tiempos["comparar"] = time.time() - inicio
        print(
            f"[comparar] {len(textos):,} reseñas procesadas en "
            f"{self.tiempos['comparar']:.1f} s"
        )

        return self

    # ---------------------------------------------------------
    # RESUMEN
    # ---------------------------------------------------------
    def resumen_comparacion(self):

        df = self._resultado_o_error()
        sin = self.SIN_ENTIDADES

        print("\n=== RESUMEN COMPARACION NLTK vs spaCy ===")
        print(f"Reseñas: {len(df):,}")
        print(
            f"Tokens promedio  NLTK: {df['cantidad_tokens_nltk'].mean():.1f} | "
            f"spaCy: {df['cantidad_tokens_spacy'].mean():.1f}"
        )
        print(
            f"Tokenización idéntica: {df['coincidencia_tokens'].mean() * 100:.1f}% "
            f"de las reseñas"
        )
        print(
            f"Reseñas con entidades  NLTK: {(df['entidades_nltk'] != sin).sum():,} | "
            f"spaCy: {(df['entidades_spacy'] != sin).sum():,} | "
            f"en común: {(df['entidades_en_comun'] != sin).sum():,}"
        )

        if self.tiempos:
            print("Tiempos (s): " + ", ".join(
                f"{k}={v:.1f}" for k, v in self.tiempos.items()
            ))

        return self

    # ---------------------------------------------------------
    # GUARDAR RESULTADOS
    # ---------------------------------------------------------
    def guardar_resultados(self, ruta_salida="comparacion_spacy_nltk.csv"):

        df = self._resultado_o_error()

        # Se crea la carpeta de salida si no existe
        Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(
            ruta_salida,
            index=False,
            encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL,  # evita que comas o comillas rompan las columnas
            lineterminator="\n",
        )

        print("\nArchivo generado:")
        print(ruta_salida)
        print(f"Registros: {len(df):,}")
        print(f"Columnas ({len(df.columns)}): {list(df.columns)}")

        return ruta_salida

    # ---------------------------------------------------------
    # FORMATO DE ENTIDADES (común a NLTK y spaCy)
    # ---------------------------------------------------------
    def _columnas_entidades(self, entidades, sufijo):
        """
        Devuelve las columnas de NER listas para el CSV:
          entidades_<sufijo>       'Johnny Depp (PER); Rusia (LOC); ONU (ORG)'
          organizaciones_<sufijo>  'ONU'
        """
        # quita duplicados manteniendo el orden
        unicas = list(dict.fromkeys(entidades))

        organizaciones = [texto for texto, tipo in unicas if tipo == "ORG"]

        return {
            f"entidades_{sufijo}": (
                "; ".join(f"{texto} ({tipo})" for texto, tipo in unicas)
                if unicas else self.SIN_ENTIDADES
            ),
            f"organizaciones_{sufijo}": (
                "; ".join(organizaciones) if organizaciones else self.SIN_ENTIDADES
            ),
        }

    def _entidades_en_comun(self, ents_nltk, ents_spacy):
        set_spacy = set(ents_spacy)
        return "; ".join(
            f"{t} ({tipo})"
            for t, tipo in dict.fromkeys(ents_nltk)
            if (t, tipo) in set_spacy
        ) or self.SIN_ENTIDADES

    # ---------------------------------------------------------
    # VALIDACIONES
    # ---------------------------------------------------------
    @classmethod
    def _texto_valido(cls, texto):
        if texto is None or (isinstance(texto, float) and pd.isna(texto)):
            return False
        return str(texto).strip().lower() not in cls.VALORES_VACIOS

    def _corpus_o_error(self):
        if self.df_corpus is None:
            raise RuntimeError("Primero ejecute cargar_corpus().")
        return self.df_corpus

    def _resultado_o_error(self):
        if self.df_resultado is None:
            raise RuntimeError("Primero ejecute comparar().")
        return self.df_resultado


# -------------------------------------------------------------
# EJECUCION (fuera de la clase, sin indentación)
# -------------------------------------------------------------
if __name__ == "__main__":
    RAIZ = buscar_raiz_proyecto()
    CARPETA_PROCESSED = RAIZ / "data" / "processed"
    CARPETA_RESULTS = RAIZ / "data" / "results"

    CSV_ENTRADA = CARPETA_PROCESSED / "corpus_movies_3_es.csv"
    CSV_SALIDA = CARPETA_RESULTS / "comparacion_spacy_nltk.csv"

    print(f"[rutas] entrada: {CSV_ENTRADA}")
    print(f"[rutas] salida:  {CSV_SALIDA}")

    # Para una prueba rápida: .cargar_corpus(n_filas=200)
    comparador = Comparador_NLTK_spaCy(
        CSV_ENTRADA,
        columna_texto="review_summary_es",
        modelo_spacy="es_core_news_md",
        tamano_lote=64
    )

    (
        comparador
        .cargar_corpus()
        .cargar_recursos_nltk()
        .entrenar_pos_nltk()
        .entrenar_ner_nltk()
        .cargar_spacy()
        .comparar()
        .resumen_comparacion()
    )

    comparador.guardar_resultados(CSV_SALIDA)
