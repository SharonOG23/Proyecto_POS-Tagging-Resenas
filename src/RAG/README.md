# Capa 1 — Pipeline RAG sobre reseñas

Esta carpeta contiene el motor de conocimiento del chatbot: recupera las
reseñas más relevantes para una pregunta y las entrega como contexto a un LLM.

```text
MongoDB Atlas (o CSV) → Chunking → Embeddings → FAISS → Top-K
→ Contexto + Prompt → LLM (Ollama) → Respuesta
```

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `config.py` | Lee `atlas-credentials.env` y guarda rutas, modelos y valores por defecto. |
| `fuente_datos.py` | Obtiene reseñas de MongoDB Atlas o del CSV con la misma estructura. |
| `chunking.py` | Estrategias "reseña completa" y "ventanas de oraciones" + comparación. |
| `embeddings.py` | Modelo de embeddings, prefijos E5 y caché en disco. |
| `vector_store.py` | Índice FAISS `IndexFlatIP` y recuperación Top-K. |
| `generador_llm.py` | Contexto, prompt y proveedores de LLM. |
| `pipeline_rag.py` | Orquesta los 10 pasos y expone la línea de comandos. |
| `cache/` | Se crea al ejecutar: embeddings, huella, índice, chunks y metadatos. |

## Instalación

```bash
pip install -r requirements.txt
ollama pull qwen3:4b        # alternativa ligera: ollama pull qwen3:1.7b
ollama serve                # en otra terminal
```

No hace falta instalar un SDK de Ollama: el pipeline usa su API HTTP.

## Configuración

Las variables se pueden poner en `atlas-credentials.env` (raíz del proyecto)
o exportar en el entorno:

```env
MONGODB_URI=mongodb+srv://...
MONGO_DB=movies_db
MONGO_COLLECTION=resenas

FUENTE_DATOS=mongo          # o "csv"
PERMITIR_FALLBACK_CSV=true  # si Atlas falla, usa data/processed/movies_unificado.csv
ESTRATEGIA_CHUNKING=resena_completa   # o "ventanas"
ORACIONES_POR_VENTANA=4
SOLAPAMIENTO_ORACIONES=1
MODELO_EMBEDDINGS=intfloat/multilingual-e5-small
TOP_K=5
PROVEEDOR_LLM=ollama        # ollama | openai | claude | gemini
MODELO_LLM=qwen3:4b
URL_OLLAMA=http://localhost:11434
```

## Ejecución

```bash
# Búsqueda desde MongoDB Atlas
python src/RAG/pipeline_rag.py --pregunta "¿Qué opinan sobre la fotografía?"

# Ventanas de 4 oraciones con solape de 1 y 5 chunks recuperados
python src/RAG/pipeline_rag.py --estrategia ventanas --top-k 5

# Fuente CSV (sin conexión a Atlas)
python src/RAG/pipeline_rag.py --fuente csv --limite 2000

# Comparar las dos estrategias sin descargar modelos ni consultar el LLM
python src/RAG/pipeline_rag.py --comparar

# Forzar regeneración de embeddings e índice
python src/RAG/pipeline_rag.py --recargar-cache
```

## Uso desde Python

```python
from src.RAG import pipeline_rag

respuesta = pipeline_rag(
    pregunta="¿Qué opinan los usuarios sobre la fotografía?",
    estrategia="ventanas",
    top_k=5,
    fuente="mongo",
)
print(respuesta)
```

## Caché

La primera ejecución genera los embeddings y tarda más. Las siguientes
cargan `cache/embeddings.npy` e `cache/indice.faiss` siempre que no hayan
cambiado el corpus, la estrategia ni el modelo. Para descartarla, usa
`--recargar-cache` o borra la carpeta `cache/`.

Los vectores y los chunks se guardan en el mismo orden, por lo que
`vectores[i]` y `metadatos[i]` representan siempre el mismo fragmento.

## Notas

- Con `intfloat/multilingual-e5-small` se añade `passage:` a cada chunk y
  `query:` a cada pregunta, tal como exige el modelo.
- `faiss.normalize_L2` + `IndexFlatIP` equivalen a búsqueda por coseno; el
  `score` devuelto ya es esa similitud.
- Para cambiar de proveedor de LLM solo se modifican `PROVEEDOR_LLM` y
  `MODELO_LLM`; el resto del pipeline no cambia.
