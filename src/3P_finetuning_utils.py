"""
Fine-tuning

Que hace:
    1. Lee el corpus de MongoDB (o del CSV) y lo deja listo
    2. Divide 70/15/15 (agrupado por obra en la linea A)
    3. Hace fine-tuning de DistilBETO (3 epocas)
    4. Evalua: accuracy, F1 macro, matriz de confusion, traducido vs nativo
    5. Compara contra zero-shot y TF-IDF + LogReg
    6. Guarda el modelo en models/ y las metricas en resultados/metricas.json

Para el chatbot:
    from finetuning_clasificador import cargar_clasificador, clasificar
    clf = cargar_clasificador()
    etiqueta, confianza = clasificar(clf, "Recomiendame una pelicula de terror")

"""
import os
import json
import numpy as np
import pandas as pd
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv()                                              # busca un archivo .env
    load_dotenv(find_dotenv("atlas-credentials.env"))          # o el archivo de Atlas
except ImportError:
    pass
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# =====================================================================
# CONFIGURACION  (lo unico que hay que tocar)
# =====================================================================
LINEA = "A"                     # "A" = genero  |  "B" = polaridad
SEED = 42                       # <-- numero de equipo

USAR_MONGO = True               # True = leer de MongoDB | False = leer del CSV
MONGO_DB = os.getenv("MONGO_DB", "movies_db")             # se toman del .env
MONGO_COL = os.getenv("MONGO_COLLECTION", "resenas")
RUTA_CSV = "data/corpus_resenas.csv"   # copia CSV (se genera sola al leer de Mongo)

MODELO_BASE = "dccuchile/distilbert-base-spanish-uncased"   # DistilBETO
MAX_LEN = 128                   # maximo permitido por el proyecto: 512
EPOCAS = 3                      # maximo permitido: 3
BATCH = 16
LR = 2e-5
MAX_POR_CLASE = 1000 if LINEA == "A" else 1500   # None = usar todas
MIN_POR_CLASE = 300             # (linea A) se descartan generos con menos resenas
CORRER_ZERO_SHOT = True         # poner False si quieren ahorrar tiempo
N_ZERO_SHOT = 300               # tamano de la muestra para el zero-shot

SALIDA_MODELO = "models/clasificador_finetuned"
SALIDA_RESULTADOS = "resultados"

# Nombres de columnas que usa el proyecto
COL_TEXTO = "texto_es"
COL_OBRA = "titulo_obra"
COL_ORIGEN = "origen_texto"
COL_ETIQUETA = "genero_principal" if LINEA == "A" else "polaridad"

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


# =====================================================================
# 1. DATOS
# =====================================================================
def cargar_corpus():
    """Lee de MongoDB (y guarda copia CSV) o del CSV."""
    if USAR_MONGO:
        from pymongo import MongoClient
        uri = os.getenv("MONGODB_URI") or os.getenv("MONGO_URI")
        if not uri:
            raise RuntimeError("No se encontro MONGODB_URI. Revisen que el archivo .env "
                               "este junto al script y tenga esa variable.")
        # Solo los campos necesarios (se evitan nltk / spacy / comparacion, que son pesados)
        campos = {"_id": 0, "movie_id": 1, "primaryTitle": 1, "Tipo obra": 1, "review_date": 1,
                  "review_summary_es": 1, "rating": 1, "is_spoiler": 1, "genre": 1,
                  "periodo": 1, "Fuente": 1, "valoracion": 1, "polaridad": 1}
        cliente = MongoClient(uri)
        df = pd.DataFrame(list(cliente[MONGO_DB][MONGO_COL].find({}, campos)))
        os.makedirs(os.path.dirname(RUTA_CSV), exist_ok=True)
        df.to_csv(RUTA_CSV, index=False)
        print(f"Leido de MongoDB y guardado en {RUTA_CSV}")
    else:
        df = pd.read_csv(RUTA_CSV)
    print("Resenas totales:", len(df))
    return df


def preparar(df):
    """Renombra columnas, deduce origen, calcula polaridad, filtra y balancea."""
    df = df.rename(columns={
        "review_summary_es": "texto_es",
        "primaryTitle": "titulo_obra",
        "genre": "genero_principal",
        "valoracion": "polaridad",
        "Tipo obra": "tipo_obra",
    })

    # Polaridad desde la calificacion si el documento no la trae
    # (negativa <= 4 | intermedia 4-6 | positiva > 6)
    if "polaridad" not in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        df["polaridad"] = pd.cut(df["rating"], bins=[0, 4, 6, 10],
                                 labels=["negativa", "intermedia", "positiva"]).astype(object)

    # Unificar generos
    sin_mapa = sorted(set(df["genero_principal"].dropna()) - set(MAPA_GENEROS))
    if sin_mapa:
        print("Generos sin traducir en MAPA_GENEROS (agreguenlos si son relevantes):", sin_mapa)
    df["genero_principal"] = df["genero_principal"].map(MAPA_GENEROS).fillna(df["genero_principal"])

    # origen_texto: Kaggle = traducido | FilmAffinity = nativo
    df["origen_texto"] = np.where(df["Fuente"].str.contains("filmaffinity", case=False),
                                  "nativo", "traducido")

    # Limpieza
    df = df[df["polaridad"].isin(["positiva", "intermedia", "negativa"])]
    cols = [COL_TEXTO, COL_ETIQUETA, COL_ORIGEN] + ([COL_OBRA] if LINEA == "A" else [])
    df = df.dropna(subset=cols).copy()
    df[COL_TEXTO] = df[COL_TEXTO].astype(str)
    df = df[df[COL_TEXTO].str.len() > 20]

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
    print("\nDistribucion por clase:\n", df[COL_ETIQUETA].value_counts())
    print("\nTraducido / nativo:\n", df[COL_ORIGEN].value_counts())
    return df, clases, label2id, id2label


def dividir(df):
    """70/15/15. Linea A: agrupado por obra (sin fuga). Linea B: estratificado."""
    if LINEA == "A":
        g1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
        i_tr, i_resto = next(g1.split(df, groups=df[COL_OBRA]))
        tr, resto = df.iloc[i_tr], df.iloc[i_resto]
        g2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=SEED)
        i_val, i_te = next(g2.split(resto, groups=resto[COL_OBRA]))
        val, te = resto.iloc[i_val], resto.iloc[i_te]
    else:
        tr, resto = train_test_split(df, train_size=0.70, stratify=df["label"], random_state=SEED)
        val, te = train_test_split(resto, train_size=0.50, stratify=resto["label"], random_state=SEED)

    tr, val, te = [d.reset_index(drop=True) for d in (tr, val, te)]
    print(f"\nTrain: {len(tr)} | Val: {len(val)} | Test: {len(te)}")
    if LINEA == "A":
        compartidas = set(tr[COL_OBRA]) & set(te[COL_OBRA])
        print("Obras compartidas entre train y test:", len(compartidas), "(debe ser 0)")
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


def a_dataset(d, tokenizer):
    from datasets import Dataset
    ds = Dataset.from_dict({"text": d[COL_TEXTO].tolist(), "label": d["label"].tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN),
                  batched=True, remove_columns=["text"])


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
        output_dir="./results_finetuning",
        num_train_epochs=EPOCAS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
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
    print(classification_report(y_true, y_pred, target_names=clases, zero_division=0))

    # Matriz de confusion
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clases, yticklabels=clases)
    plt.xlabel("Prediccion")
    plt.ylabel("Real")
    plt.title("Matriz de confusion - fine-tuning (test)")
    plt.tight_layout()
    ruta = f"{SALIDA_RESULTADOS}/matriz_confusion_finetuning.png"
    plt.savefig(ruta, dpi=150)
    plt.close()
    print("Matriz de confusion guardada en", ruta)

    # Desglose traducido vs nativo
    por_origen = {}
    for origen in df_test[COL_ORIGEN].unique():
        m = (df_test[COL_ORIGEN] == origen).values
        por_origen[origen] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
            "f1_macro": float(f1_score(y_true[m], y_pred[m], average="macro")),
        }
    print("\nPor origen del texto:")
    print(pd.DataFrame(por_origen).T)
    return acc, f1, por_origen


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
    f1 = f1_score(muestra[COL_ETIQUETA], preds, average="macro")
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


def guardar_metricas(metricas):
    """Actualiza metricas.json sin borrar lo que ya tenga (ej. conversaciones del chatbot)."""
    ruta = f"{SALIDA_RESULTADOS}/metricas.json"
    previo = {}
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            previo = json.load(f)
    previo["clasificador"] = metricas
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
    salida = clf(texto)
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
    acc_ft, f1_ft, por_origen = evaluar(trainer, test_ds, df_test, clases)

    # 4. Baselines
    acc_lr, f1_lr = baseline_tfidf(df_train, df_test)
    if CORRER_ZERO_SHOT:
        acc_zs, f1_zs, n_zs = baseline_zero_shot(df_test, clases)
    else:
        acc_zs = f1_zs = n_zs = None

    print("\n=== COMPARACION ===")
    print(pd.DataFrame({
        "Modelo": ["Zero-shot (NLI)", "TF-IDF + LogReg (P2)", "Fine-tuning DistilBETO"],
        "Accuracy": [acc_zs, acc_lr, acc_ft],
        "F1 macro": [f1_zs, f1_lr, f1_ft],
    }).round(4).to_string(index=False))

    # 5. Guardar modelo y metricas
    trainer.save_model(SALIDA_MODELO)
    tokenizer.save_pretrained(SALIDA_MODELO)
    print("Modelo guardado en", SALIDA_MODELO)

    guardar_metricas({
        "linea": LINEA,
        "modelo_base": MODELO_BASE,
        "seed": SEED,
        "clases": clases,
        "n_train": len(df_train), "n_val": len(df_val), "n_test": len(df_test),
        "finetuning": {"accuracy": float(acc_ft), "f1_macro": float(f1_ft)},
        "por_origen_texto": por_origen,
        "zero_shot": {"accuracy": acc_zs, "f1_macro": f1_zs, "n_muestra": n_zs},
        "tfidf_logreg_p2": {"accuracy": float(acc_lr), "f1_macro": float(f1_lr)},
    })

    # 6. Prueba rapida
    clf = cargar_clasificador()
    print("\n=== PRUEBA RAPIDA ===")
    for e in ["Recomiéndame una película de terror que no sea predecible",
              "Una comedia muy divertida con diálogos ingeniosos",
              "El drama me hizo llorar, las actuaciones fueron conmovedoras"]:
        etiqueta, conf = clasificar(clf, e)
        print(f"{e}\n  -> {etiqueta} ({conf:.1%})")


if __name__ == "__main__":
    main()