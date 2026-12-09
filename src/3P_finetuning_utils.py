"""
Fine-tuning de DistilBETO (dccuchile/distilbert-base-spanish-uncased)
sobre el corpus de resenas de cine y series en espanol.
 
Que hace:
    1. Lee el corpus de MongoDB (movies_db.resenas) o, si no conecta, del CSV local
       data/processed/corpus_movies_3_es.csv, y lo deja listo
    2. Divide 70/15/15 (agrupado por obra en la linea A)
    3. Hace fine-tuning de DistilBETO (3 epocas)
    4. Evalua: accuracy, F1 macro, matriz de confusion
    5. Compara contra zero-shot y TF-IDF + LogReg
       (linea B: tambien contra los sentimientos ya calculados en el corpus,
        sent_beto_label y sent_multi_estrellas)
    6. Guarda el modelo en data/results/finetunning_movies/ y las metricas en resultados/metricas.json
 
Esquema esperado (Mongo y CSV comparten los mismos campos; el CSV no trae _id ni indice_csv):
    movie_id, primaryTitle, Tipo obra, review_date, review_summary, rating (1-10),
    is_spoiler (bool en Mongo, "True"/"False" en el CSV), genre, duration, release_date,
    periodo, plot_summary, Fuente, review_summary_es, plot_summary_es,
    sent_multi_estrellas (1-5), sent_multi_score, sent_beto_label (POS/NEU/NEG), sent_beto_score
 
Requisitos:
    pip install "transformers>=4.41" datasets torch scikit-learn pandas matplotlib seaborn
    pip install pymongo python-dotenv certifi        # "pymongo[srv]" si la URI es mongodb+srv://
 
Para el chatbot:
    from finetuning_clasificador import cargar_clasificador, clasificar
    clf = cargar_clasificador()
    etiqueta, confianza = clasificar(clf, "Recomiendame una pelicula de terror")
"""
import os
import json
import dataclasses
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv()                                              # busca un archivo .env
    load_dotenv(find_dotenv("atlas-credentials.env"))          # o el archivo de Atlas
except ImportError:
    pass
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
 
# =====================================================================
# RUTAS: todas se calculan desde la raiz del proyecto, asi el script funciona
# igual sin importar desde que carpeta se ejecute.
# =====================================================================
NOMBRE_PROYECTO = "Proyecto_POS-Tagging-Resenas"
 
 
def _raiz_proyecto():
    """Sube desde este archivo hasta la carpeta NOMBRE_PROYECTO (si no la encuentra,
    usa la carpeta del script)."""
    aqui = Path(__file__).resolve().parent
    for carpeta in (aqui, *aqui.parents):
        if carpeta.name == NOMBRE_PROYECTO:
            return carpeta
    print(f"[aviso] No se encontro la carpeta {NOMBRE_PROYECTO}; se usa {aqui} como raiz")
    return aqui
 
 
RAIZ = _raiz_proyecto()
 
# =====================================================================
# CONFIGURACION  (lo unico que hay que tocar)
# =====================================================================
LINEA = "A"                     # "A" = genero  |  "B" = polaridad
SEED = 42                       # <-- numero de equipo
 
USAR_MONGO = True               # True = intenta MongoDB y, si falla, usa RUTA_CSV | False = solo CSV
MONGO_DB = os.getenv("MONGO_DB", "movies_db")             # se toman del .env
MONGO_COL = os.getenv("MONGO_COLLECTION", "resenas")
RUTA_CSV = str(RAIZ / "data" / "processed" / "corpus_movies_3_es.csv")   # corpus local (respaldo si Mongo falla)
RUTA_COPIA_MONGO = str(RAIZ / "data" / "corpus_resenas.csv")   # copia de lo leido de Mongo (no pisa el corpus local)
 
# (solo linea B) De donde sale la etiqueta de polaridad:
#   "rating"     -> calificacion del usuario (1-10). Etiqueta humana: es la recomendada.
#   "beto"       -> sent_beto_label (POS/NEU/NEG) calculado con finiteautomata/beto-sentiment-analysis
#   "estrellas"  -> sent_multi_estrellas (1-5) calculado con nlptown/bert-base-multilingual
# OJO: con "beto" o "estrellas" el modelo aprende a imitar a otro modelo (destilacion) y las
# metricas miden cuanto se parece a ese modelo, no a la opinion real del usuario.
FUENTE_POLARIDAD = "rating"
# Cortes del rating 1-10: negativa 1-4 | intermedia 5-6 | positiva 7-10
CORTES_RATING = [0, 4, 6, 10]
 
# (solo linea A) True = el texto de entrada es "resena. sinopsis" (review_summary_es +
# plot_summary_es). La sinopsis describe la trama y da mucha mas pista del genero que la
# resena sola. False = solo la resena (mas parecido a las preguntas del chatbot).
# OJO: la sinopsis se repite en todas las resenas de una pelicula y hay pocas peliculas
# por genero (Horror 43, Biography 63...). Con TF-IDF empeoro (F1 0.296 -> 0.240) porque
# memoriza nombres/tramas de peliculas que no estan en test. Por eso queda en False.
USAR_SINOPSIS = False
 
EXCLUIR_SPOILERS = False        # True = descarta resenas con is_spoiler = True
MIN_CARACTERES = 20             # resenas mas cortas se descartan (review_summary es un titular corto)
 
MODELO_BASE = "dccuchile/distilbert-base-spanish-uncased"   # DistilBETO
MAX_LEN = 256 if (USAR_SINOPSIS and LINEA == "A") else 128  # maximo permitido: 512
EPOCAS = 3                      # maximo permitido: 3
BATCH = 16
LR = 2e-5
WARMUP = 0.1                    # fraccion de pasos de calentamiento
MAX_POR_CLASE = 1000 if LINEA == "A" else 1500   # None = usar todas
MIN_POR_CLASE = 300             # (linea A) se descartan generos con menos resenas
CORRER_ZERO_SHOT = True         # poner False si quieren ahorrar tiempo
N_ZERO_SHOT = 300               # tamano de la muestra para el zero-shot
 
SALIDA_MODELO = str(RAIZ / "data" / "results" / "finetunning_movies")   # modelo entrenado
SALIDA_RESULTADOS = str(RAIZ / "resultados")                             # metricas y graficos
SALIDA_CHECKPOINTS = str(RAIZ / "results_finetuning")                    # checkpoints del Trainer
 
# Nombres de columnas que usa el proyecto
COL_TEXTO = "texto_es"
COL_OBRA = "titulo_obra"
COL_GRUPO = "obra_id"           # movie_id (o el titulo si falta): clave para agrupar sin fuga
COL_ETIQUETA = "genero_principal" if LINEA == "A" else "polaridad"
CLASES_POLARIDAD = ["negativa", "intermedia", "positiva"]
 
# Campos que se leen de Mongo (los demas no se usan y solo ocupan memoria)
CAMPOS_MONGO = ["movie_id", "primaryTitle", "Tipo obra", "review_date", "review_summary_es",
                "rating", "is_spoiler", "genre", "periodo", "Fuente", "plot_summary_es",
                "sent_multi_estrellas", "sent_multi_score", "sent_beto_label", "sent_beto_score"]
 
# En MongoDB el campo "genre" ya trae UN solo genero por resena y el corpus esta
# balanceado (8 generos x 3125), asi que NO se reetiqueta.
# Solo poner True si se carga un corpus donde "genre" sea la lista alfabetica de IMDb
# ("Biography, Crime, Drama"): entonces se elige el mas distintivo segun PRIORIDAD_GENEROS.
REETIQUETAR_GENERO = False
RUTA_GENEROS_IMDB = str(RAIZ / "data" / "raw" / "IMDB_movie_details.csv") # columnas movie_id, genre
PRIORIDAD_GENEROS = ["Animation", "Horror", "Biography", "Crime",
                     "Comedy", "Adventure", "Action", "Drama"]
 
# Los generos vienen mezclados en ingles (Kaggle) y espanol (FilmAffinity)
MAPA_GENEROS = {
    "Action": "Acción", "Acción": "Acción",
    "Adventure": "Aventura", "Aventuras": "Aventura",
    "Comedy": "Comedia", "Comedia": "Comedia",
    "Animation": "Animación", "Animación": "Animación",
    "Crime": "Crimen", "Cine negro": "Crimen",
    "Drama": "Drama", "Biography": "Biografía",
    "Documental": "Documental", "Documentary": "Documental",
    "Thriller": "Thriller", "Intriga": "Thriller", "Mystery": "Thriller",
    "Terror": "Terror", "Horror": "Terror",
    "Ciencia ficción": "Ciencia ficción", "Sci-Fi": "Ciencia ficción",
    "Fantástico": "Fantástico", "Fantasy": "Fantástico",
    "Romance": "Romance", "Western": "Western",
}
 
# Sentimientos precalculados del corpus -> polaridad del proyecto
MAPA_BETO = {"POS": "positiva", "NEU": "intermedia", "NEG": "negativa"}
MAPA_ESTRELLAS = {1: "negativa", 2: "negativa", 3: "intermedia", 4: "positiva", 5: "positiva"}
 
 
# =====================================================================
# 1. DATOS
# =====================================================================
def leer_mongo():
    """Lee la coleccion de MongoDB. Lanza una excepcion si no se puede conectar."""
    from pymongo import MongoClient
    uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI") or os.getenv("ATLAS_URI")
    if not uri:
        raise RuntimeError("no se encontro MONGO_URI / MONGODB_URI en el .env")
    # Timeout corto: si no hay conexion falla en ~10 s en vez de quedarse colgado
    opciones = {"serverSelectionTimeoutMS": 10000}
    try:                                   # certificados actualizados (evita fallos TLS en Windows)
        import certifi
        if uri.startswith("mongodb+srv://"):
            opciones["tlsCAFile"] = certifi.where()
    except ImportError:
        pass
    # Solo los campos necesarios (sin _id: ObjectId no se guarda bien en CSV)
    proyeccion = {"_id": 0, **{c: 1 for c in CAMPOS_MONGO}}
    cliente = MongoClient(uri, **opciones)
    try:
        cliente.admin.command("ping")
        df = pd.DataFrame(list(cliente[MONGO_DB][MONGO_COL].find({}, proyeccion)))
    finally:
        cliente.close()
    if df.empty:
        raise RuntimeError(f"la coleccion {MONGO_DB}.{MONGO_COL} esta vacia")
    return df
 
 
def leer_csv(ruta):
    """Lee el CSV local con los tipos del esquema."""
    df = pd.read_csv(ruta, encoding="utf-8",
                     dtype={"movie_id": str, "sent_beto_label": str, "Fuente": str})
    return df
 
 
def cargar_corpus():
    """Intenta leer de MongoDB (y guarda copia CSV); si no se conecta, usa el CSV local."""
    if USAR_MONGO:
        try:
            df = leer_mongo()
            os.makedirs(os.path.dirname(RUTA_COPIA_MONGO), exist_ok=True)
            df.to_csv(RUTA_COPIA_MONGO, index=False)
            print(f"Leido de MongoDB ({MONGO_DB}.{MONGO_COL}) y guardado en {RUTA_COPIA_MONGO}")
            print("Resenas totales:", len(df))
            return df
        except Exception as e:
            print(f"[aviso] No se pudo leer de MongoDB ({type(e).__name__}: {e}).\n"
                  f"        Se usa el CSV local {RUTA_CSV}")
    if not os.path.exists(RUTA_CSV):
        raise FileNotFoundError(f"No se pudo leer de MongoDB y no existe el CSV local {RUTA_CSV}")
    df = leer_csv(RUTA_CSV)
    print(f"Leido del CSV local {RUTA_CSV}")
    print("Resenas totales:", len(df))
    return df
 
 
def _a_bool(v):
    """is_spoiler llega como bool (Mongo) o como texto "True"/"False" (CSV)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "si", "sí", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    return None
 
 
def normalizar_tipos(df):
    """Deja Mongo y CSV con los mismos tipos (el CSV lo lee todo como texto/float)."""
    df = df.copy()
    for col in ("rating", "sent_multi_estrellas", "sent_multi_score", "sent_beto_score"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "is_spoiler" in df.columns:
        df["is_spoiler"] = df["is_spoiler"].map(_a_bool)
    if "sent_beto_label" in df.columns:
        df["sent_beto_label"] = df["sent_beto_label"].astype("string").str.strip().str.upper()
    for col in ("movie_id", "primaryTitle", "review_summary_es", "plot_summary_es", "genre", "Fuente"):
        if col in df.columns:
            df[col] = df[col].where(df[col].notna(), None)
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
            df[col] = df[col].replace("", None)
    return df
 
 
def reetiquetar_genero(df):
    """Reemplaza el 'primer genero alfabetico' por el mas distintivo de la pelicula."""
    import ast
    if "movie_id" not in df.columns or not os.path.exists(RUTA_GENEROS_IMDB):
        print(f"[aviso] No se pudo reetiquetar (falta movie_id o {RUTA_GENEROS_IMDB}); "
              "se usa el primer genero.")
        return df
 
    det = pd.read_csv(RUTA_GENEROS_IMDB, usecols=["movie_id", "genre"]).drop_duplicates("movie_id")
 
    def _lista(g):
        try:
            return ast.literal_eval(g) if isinstance(g, str) and g.startswith("[") else str(g).split(",")
        except (ValueError, SyntaxError):
            return []
 
    def _elegir(lista):
        lista = [x.strip() for x in lista]
        for gen in PRIORIDAD_GENEROS:
            if gen in lista:
                return gen
        return None
 
    mapa = dict(zip(det["movie_id"], det["genre"].apply(_lista).apply(_elegir)))
    nuevo = df["movie_id"].map(mapa)
    cambiadas = (nuevo.notna() & (nuevo != df["genero_principal"])).mean()
    df["genero_principal"] = nuevo.fillna(df["genero_principal"])
    print(f"Genero reetiquetado por prioridad: {cambiadas:.1%} de las resenas cambiaron de etiqueta")
    return df
 
 
def calcular_polaridad(df):
    """Columna 'polaridad' segun FUENTE_POLARIDAD (y las de referencia de los modelos previos)."""
    if "rating" in df.columns:
        df["polaridad_rating"] = pd.cut(df["rating"], bins=CORTES_RATING,
                                        labels=CLASES_POLARIDAD).astype(object)
    if "sent_beto_label" in df.columns:
        df["polaridad_beto"] = df["sent_beto_label"].map(MAPA_BETO).astype(object)
    if "sent_multi_estrellas" in df.columns:
        df["polaridad_estrellas"] = df["sent_multi_estrellas"].map(MAPA_ESTRELLAS).astype(object)
 
    col = f"polaridad_{FUENTE_POLARIDAD}"
    if col not in df.columns:
        raise ValueError(f"FUENTE_POLARIDAD='{FUENTE_POLARIDAD}' pero el corpus no tiene el campo "
                         "necesario (rating / sent_beto_label / sent_multi_estrellas)")
    df["polaridad"] = df[col]
    return df
 
 
def preparar(df):
    """Normaliza tipos, renombra columnas, calcula polaridad, filtra y balancea."""
    df = normalizar_tipos(df)
 
    df = df.rename(columns={
        "review_summary_es": COL_TEXTO,
        "primaryTitle": COL_OBRA,
        "genre": "genero_principal",
        "Tipo obra": "tipo_obra",
    })
 
    # Clave de obra: movie_id (dos peliculas pueden compartir titulo); si falta, el titulo
    obra_id = df["movie_id"] if "movie_id" in df.columns else pd.Series(None, index=df.index)
    df[COL_GRUPO] = obra_id.fillna(df[COL_OBRA])
 
    # Duplicados: la coleccion puede tener la misma resena cargada por dos importadores.
    # Ademas una resena repetida en train y test inflaria las metricas.
    antes = len(df)
    df = df.drop_duplicates(subset=[COL_GRUPO, COL_TEXTO])
    if len(df) < antes:
        print(f"Resenas duplicadas eliminadas: {antes - len(df)}")
 
    if EXCLUIR_SPOILERS and "is_spoiler" in df.columns:
        antes = len(df)
        df = df[df["is_spoiler"] != True]          # noqa: E712 (None se conserva)
        print(f"Resenas con spoiler descartadas: {antes - len(df)}")
 
    # Linea A: resena + sinopsis como texto de entrada (solo si la resena existe)
    if LINEA == "A" and USAR_SINOPSIS:
        if "plot_summary_es" in df.columns:
            resena = df[COL_TEXTO]
            sinopsis = df["plot_summary_es"].fillna("").astype(str).str.strip()
            combinado = (resena.astype(str).str.strip().str.rstrip(".") + ". " + sinopsis).str.strip()
            df[COL_TEXTO] = combinado.where(resena.notna())
            print("Texto de entrada: resena + sinopsis")
        else:
            print("[aviso] No hay plot_summary_es en el corpus; se usa solo la resena.")
 
    # El genero puede venir como lista o como "Action, Drama": se toma el primero
    def _primer_genero(g):
        if isinstance(g, (list, tuple, np.ndarray)):
            g = g[0] if len(g) else None
        if isinstance(g, str):
            g = g.split(",")[0].split("|")[0].strip() or None
        return g
    df["genero_principal"] = df["genero_principal"].apply(_primer_genero)
    if LINEA == "A" and REETIQUETAR_GENERO:
        df = reetiquetar_genero(df)
 
    # Polaridad (rating del usuario o sentimiento precalculado, ver FUENTE_POLARIDAD)
    df = calcular_polaridad(df)
 
    # Unificar generos
    sin_mapa = sorted(set(df["genero_principal"].dropna()) - set(MAPA_GENEROS))
    if sin_mapa:
        print("Generos sin traducir en MAPA_GENEROS (agreguenlos si son relevantes):", sin_mapa)
    df["genero_principal"] = df["genero_principal"].map(MAPA_GENEROS).fillna(df["genero_principal"])
 
    # Limpieza (la polaridad solo se exige en la linea B: en la A no se pierden resenas sin rating)
    if LINEA == "B":
        df = df[df["polaridad"].isin(CLASES_POLARIDAD)]
    cols = [COL_TEXTO, COL_ETIQUETA] + ([COL_OBRA, COL_GRUPO] if LINEA == "A" else [])
    df = df.dropna(subset=cols).copy()
    df[COL_TEXTO] = df[COL_TEXTO].astype(str)
    cortas = (df[COL_TEXTO].str.len() <= MIN_CARACTERES).sum()
    df = df[df[COL_TEXTO].str.len() > MIN_CARACTERES]
    print(f"Resenas descartadas por tener {MIN_CARACTERES} caracteres o menos: {cortas}")
 
    # Linea A: descartar generos con muy pocas resenas
    if LINEA == "A":
        conteo = df[COL_ETIQUETA].value_counts()
        validas = conteo[conteo >= MIN_POR_CLASE].index
        print("Generos descartados por tener pocas resenas:", sorted(set(conteo.index) - set(validas)))
        df = df[df[COL_ETIQUETA].isin(validas)]
 
    # Balanceo simple: maximo N por clase
    if MAX_POR_CLASE:
        df = (df.sample(frac=1, random_state=SEED)
                .groupby(COL_ETIQUETA).head(MAX_POR_CLASE))
    df = df.reset_index(drop=True)
 
    clases = sorted(df[COL_ETIQUETA].unique())
    label2id = {c: i for i, c in enumerate(clases)}
    id2label = {i: c for c, i in label2id.items()}
    df["label"] = df[COL_ETIQUETA].map(label2id)
 
    print("Resenas usadas:", len(df))
    if LINEA == "B":
        print("Fuente de la polaridad:", FUENTE_POLARIDAD)
    print("\nDistribucion por clase:\n", df[COL_ETIQUETA].value_counts())
    return df, clases, label2id, id2label
 
 
def dividir(df):
    """~70/15/15. Linea A: agrupado por obra (sin fuga) Y estratificado por genero,
    para que val/test tengan una distribucion de clases parecida a train.
    Linea B: estratificado."""
    if LINEA == "A":
        # 1er corte: 1 de 7 folds (~15%) para test
        sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
        i_resto, i_te = next(sgk.split(df, df["label"], groups=df[COL_GRUPO]))
        resto, te = df.iloc[i_resto], df.iloc[i_te]
        # 2do corte: 1 de 6 folds del resto (~15% del total) para validacion
        sgk2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
        i_tr, i_val = next(sgk2.split(resto, resto["label"], groups=resto[COL_GRUPO]))
        tr, val = resto.iloc[i_tr], resto.iloc[i_val]
    else:
        tr, resto = train_test_split(df, train_size=0.70, stratify=df["label"], random_state=SEED)
        val, te = train_test_split(resto, train_size=0.50, stratify=resto["label"], random_state=SEED)
 
    tr, val, te = [d.reset_index(drop=True) for d in (tr, val, te)]
    print(f"\nTrain: {len(tr)} | Val: {len(val)} | Test: {len(te)}")
    if LINEA == "A":
        compartidas = set(tr[COL_GRUPO]) & set(te[COL_GRUPO])
        print("Obras compartidas entre train y test:", len(compartidas), "(debe ser 0)")
    print("\nDistribucion por clase (proporcion):")
    print(pd.DataFrame({n: d[COL_ETIQUETA].value_counts(normalize=True)
                        for n, d in (("train", tr), ("val", val), ("test", te))}).round(3))
    return tr, val, te
 
 
# =====================================================================
# 2. FINE-TUNING
# =====================================================================
def fijar_semilla():
    import random
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
 
 
def _normalizar_entrada(texto):
    """DistilBETO es 'uncased': se pasa en minusculas por si el tokenizer no lo hace solo."""
    return str(texto).lower()
 
 
def a_dataset(d, tokenizer):
    from datasets import Dataset
    ds = Dataset.from_dict({"text": [_normalizar_entrada(t) for t in d[COL_TEXTO]],
                            "label": d["label"].tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])
 
 
def _args_warmup():
    """transformers 4.x usa warmup_ratio (warmup_steps es entero: 0.1 = 0 pasos).
    transformers 5.x elimino warmup_ratio y warmup_steps < 1 se interpreta como fraccion."""
    from transformers import TrainingArguments
    campos = {f.name for f in dataclasses.fields(TrainingArguments)}
    return {"warmup_ratio": WARMUP} if "warmup_ratio" in campos else {"warmup_steps": WARMUP}
 
 
def entrenar(df_train, df_val, df_test, clases, label2id, id2label):
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              TrainingArguments, Trainer, DataCollatorWithPadding)
 
    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    train_ds = a_dataset(df_train, tokenizer)
    val_ds = a_dataset(df_val, tokenizer)
    test_ds = a_dataset(df_test, tokenizer)
 
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE, num_labels=len(clases), id2label=id2label, label2id=label2id)
 
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds),
                "f1_macro": f1_score(labels, preds, average="macro")}
 
    args = TrainingArguments(
        output_dir=SALIDA_CHECKPOINTS,
        num_train_epochs=EPOCAS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        weight_decay=0.01,
        **_args_warmup(),                 # 10% de pasos de calentamiento
        eval_strategy="epoch",
        save_strategy="epoch",            # necesario para quedarse con la mejor epoca
        save_total_limit=1,
        load_best_model_at_end=True,      # el modelo final es el de mejor F1 en validacion
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )
    trainer = Trainer(model=modelo, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()
    return trainer, tokenizer, test_ds
 
 
# =====================================================================
# 3. EVALUACION Y BASELINES
# =====================================================================
def evaluar(trainer, test_ds, df_test, clases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
 
    pred = trainer.predict(test_ds)
    y_true = pred.label_ids
    y_pred = np.argmax(pred.predictions, axis=-1)
 
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== FINE-TUNING (test) ===\nAccuracy: {acc:.4f} | F1 macro: {f1:.4f}\n")
    # labels explicitos: evita error si alguna clase no aparece en test
    etiquetas = list(range(len(clases)))
    print(classification_report(y_true, y_pred, labels=etiquetas, target_names=clases,
                                zero_division=0))
 
    # Matriz de confusion
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clases, yticklabels=clases)
    plt.xlabel("Prediccion")
    plt.ylabel("Real")
    plt.title(f"Matriz de confusion - fine-tuning linea {LINEA} (test)")
    plt.tight_layout()
    ruta = f"{SALIDA_RESULTADOS}/matriz_confusion_finetuning_{LINEA}.png"
    plt.savefig(ruta, dpi=150)
    plt.close()
    print("Matriz de confusion guardada en", ruta)
    return acc, f1
 
 
def baseline_zero_shot(df_test, clases):
    import torch
    from transformers import pipeline
    muestra = df_test.sample(min(N_ZERO_SHOT, len(df_test)), random_state=SEED)
    zs = pipeline("zero-shot-classification",
                  model="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                  device=0 if torch.cuda.is_available() else -1)
    plantilla = ("Esta reseña corresponde a una película de {}." if LINEA == "A"
                 else "La opinión de esta reseña es {}.")
    preds = [zs(t[:1500], candidate_labels=clases, hypothesis_template=plantilla)["labels"][0]
             for t in muestra[COL_TEXTO]]
    acc = accuracy_score(muestra[COL_ETIQUETA], preds)
    f1 = f1_score(muestra[COL_ETIQUETA], preds, average="macro", labels=clases, zero_division=0)
    print(f"\n=== ZERO-SHOT === Accuracy: {acc:.4f} | F1 macro: {f1:.4f} (n={len(muestra)})")
    return acc, f1, len(muestra)
 
 
def baseline_tfidf(df_train, df_test):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr = tfidf.fit_transform(df_train[COL_TEXTO])
    Xte = tfidf.transform(df_test[COL_TEXTO])
    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, df_train["label"])
    pred = lr.predict(Xte)
    acc = accuracy_score(df_test["label"], pred)
    f1 = f1_score(df_test["label"], pred, average="macro")
    print(f"\n=== TF-IDF + LOGREG (referencia Proyecto 2) === Accuracy: {acc:.4f} | F1 macro: {f1:.4f}")
    return acc, f1
 
 
def baseline_sentimiento_precalculado(df_test):
    """(Linea B) Compara las etiquetas del test con los sentimientos que ya trae el corpus
    (sent_beto_label y sent_multi_estrellas). Es un zero-shot gratis: no hay que correr nada.
    Se omite la columna que se uso como etiqueta (compararla consigo misma daria 1.0)."""
    resultados = {}
    for nombre in ("beto", "estrellas"):
        col = f"polaridad_{nombre}"
        if nombre == FUENTE_POLARIDAD or col not in df_test.columns:
            continue
        m = df_test[col].isin(CLASES_POLARIDAD)
        if not m.any():
            continue
        y_true, y_pred = df_test.loc[m, COL_ETIQUETA], df_test.loc[m, col]
        resultados[nombre] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                       labels=CLASES_POLARIDAD, zero_division=0)),
        }
        print(f"\n=== SENTIMIENTO PRECALCULADO ({col}) === Accuracy: "
              f"{resultados[nombre]['accuracy']:.4f} | F1 macro: {resultados[nombre]['f1_macro']:.4f} "
              f"(n={resultados[nombre]['n']})")
    return resultados
 
 
def guardar_metricas(metricas):
    """Actualiza metricas.json sin borrar lo que ya tenga (ej. conversaciones del chatbot).
    Se guarda por linea para que correr la B no pise los resultados de la A."""
    ruta = f"{SALIDA_RESULTADOS}/metricas.json"
    previo = {}
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            previo = json.load(f)
    clasif = previo.get("clasificador", {})
    if "linea" in clasif:                      # formato antiguo (una sola linea)
        clasif = {f"linea_{clasif['linea']}": clasif}
    clasif[f"linea_{LINEA}"] = metricas
    previo["clasificador"] = clasif
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(previo, f, ensure_ascii=False, indent=2)
    print("Metricas guardadas en", ruta)
 
 
# =====================================================================
# 4. USO EN EL CHATBOT
# =====================================================================
def cargar_clasificador(ruta=SALIDA_MODELO):
    import torch
    from transformers import pipeline
    return pipeline("text-classification", model=ruta, tokenizer=ruta,
                    truncation=True, max_length=MAX_LEN, top_k=None,
                    device=0 if torch.cuda.is_available() else -1)
 
 
def clasificar(clf, texto):
    """Devuelve (etiqueta_principal, confianza)."""
    salida = clf(_normalizar_entrada(texto))
    salida = salida[0] if isinstance(salida[0], list) else salida
    mejor = max(salida, key=lambda x: x["score"])
    return mejor["label"], mejor["score"]
 
 
# =====================================================================
# MAIN
# =====================================================================
def main():
    os.makedirs(SALIDA_MODELO, exist_ok=True)
    os.makedirs(SALIDA_RESULTADOS, exist_ok=True)
    fijar_semilla()
 
    # 1. Datos
    df = cargar_corpus()
    df, clases, label2id, id2label = preparar(df)
    df_train, df_val, df_test = dividir(df)
 
    # 2. Fine-tuning
    trainer, tokenizer, test_ds = entrenar(df_train, df_val, df_test, clases, label2id, id2label)
 
    # 3. Evaluacion
    acc_ft, f1_ft = evaluar(trainer, test_ds, df_test, clases)
 
    # 4. Baselines
    acc_lr, f1_lr = baseline_tfidf(df_train, df_test)
    if CORRER_ZERO_SHOT:
        acc_zs, f1_zs, n_zs = baseline_zero_shot(df_test, clases)
    else:
        acc_zs = f1_zs = n_zs = None
    precalc = baseline_sentimiento_precalculado(df_test) if LINEA == "B" else {}
 
    filas = [("Zero-shot (NLI)", acc_zs, f1_zs), ("TF-IDF + LogReg (P2)", acc_lr, f1_lr)]
    filas += [(f"Sentimiento precalculado ({k})", v["accuracy"], v["f1_macro"]) for k, v in precalc.items()]
    filas += [("Fine-tuning DistilBETO", acc_ft, f1_ft)]
    print("\n=== COMPARACION ===")
    print(pd.DataFrame(filas, columns=["Modelo", "Accuracy", "F1 macro"]).round(4).to_string(index=False))
 
    # 5. Guardar modelo y metricas
    trainer.save_model(SALIDA_MODELO)
    tokenizer.save_pretrained(SALIDA_MODELO)
    print("Modelo guardado en", SALIDA_MODELO)
 
    guardar_metricas({
        "linea": LINEA,
        "modelo_base": MODELO_BASE,
        "texto_entrada": "resena + sinopsis" if (LINEA == "A" and USAR_SINOPSIS) else "resena",
        "fuente_polaridad": FUENTE_POLARIDAD if LINEA == "B" else None,
        "max_len": MAX_LEN,
        "seed": SEED,
        "clases": clases,
        "n_train": len(df_train), "n_val": len(df_val), "n_test": len(df_test),
        "finetuning": {"accuracy": float(acc_ft), "f1_macro": float(f1_ft)},
        "zero_shot": {"accuracy": acc_zs, "f1_macro": f1_zs, "n_muestra": n_zs},
        "tfidf_logreg_p2": {"accuracy": float(acc_lr), "f1_macro": float(f1_lr)},
        "sentimiento_precalculado": precalc or None,
    })
 
    # 6. Prueba rapida
    clf = cargar_clasificador()
    print("\n=== PRUEBA RAPIDA ===")
    ejemplos = (["Recomiéndame una película de terror que no sea predecible",
                 "Una comedia muy divertida con diálogos ingeniosos",
                 "El drama me hizo llorar, las actuaciones fueron conmovedoras"] if LINEA == "A" else
                ["Una obra maestra, la volvería a ver mil veces",
                 "Está bien, entretenida pero se olvida rápido",
                 "Aburrida y predecible, perdí dos horas de mi vida"])
    for e in ejemplos:
        etiqueta, conf = clasificar(clf, e)
        print(f"{e}\n  -> {etiqueta} ({conf:.1%})")
 
 
if __name__ == "__main__":
    main()