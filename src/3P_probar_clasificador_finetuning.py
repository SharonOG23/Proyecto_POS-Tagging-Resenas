"""
Probador interactivo del clasificador DistilBETO entrenado con 3P_finetuning_utils.py

Carga el modelo guardado en
    Proyecto_POS-Tagging-Resenas/data/results/finetunning_movies
y permite hacerle preguntas desde la consola. No depende del script de entrenamiento:
solo necesita el modelo guardado (config.json, pesos y tokenizer).

Uso desde la consola (con el entorno del proyecto activado):
    python src/probar_clasificador.py                      # modo interactivo
    python src/probar_clasificador.py "Una comedia muy divertida"   # una o varias frases
    python src/probar_clasificador.py --top 3 --modelo ruta/a/otro_modelo

Uso desde Python o un notebook:
    from probar_clasificador import ProbadorClasificador
    p = ProbadorClasificador()
    p.predecir("Recomiéndame una película de terror")     # -> ("Terror", 0.87)
    p.probabilidades("Recomiéndame una película de terror", top=3)
    p.consola()

Requisitos: pip install torch transformers
"""
import argparse
import sys
from pathlib import Path

NOMBRE_PROYECTO = "Proyecto_POS-Tagging-Resenas"
SUBRUTA_MODELO = Path("data") / "results" / "finetunning_movies"


def _raiz_proyecto():
    """Sube desde este archivo hasta la carpeta del proyecto (si no, usa la carpeta del script)."""
    aqui = Path(__file__).resolve().parent
    for carpeta in (aqui, *aqui.parents):
        if carpeta.name == NOMBRE_PROYECTO:
            return carpeta
    return aqui


RUTA_MODELO_POR_DEFECTO = _raiz_proyecto() / SUBRUTA_MODELO


class ProbadorClasificador:
    """Carga el clasificador fine-tuneado y responde con la etiqueta mas probable."""

    EJEMPLOS = [
        "Recomiéndame una película de terror que no sea predecible",
        "Una comedia muy divertida con diálogos ingeniosos",
        "El drama me hizo llorar, las actuaciones fueron conmovedoras",
        "Quiero algo animado para ver con mis hijos",
        "Una obra maestra, la volvería a ver mil veces",
        "Aburrida y predecible, perdí dos horas de mi vida",
    ]

    def __init__(self, ruta_modelo=None, max_len=128, dispositivo=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.ruta = Path(ruta_modelo) if ruta_modelo else RUTA_MODELO_POR_DEFECTO
        if not (self.ruta / "config.json").exists():
            raise FileNotFoundError(
                f"No se encontro el modelo en {self.ruta}\n"
                "Entrenen primero con 3P_finetuning_utils.py o indiquen la ruta con --modelo")

        self.torch = torch
        self.max_len = max_len
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.ruta)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(self.ruta)
        self.modelo.to(self.dispositivo).eval()
        self.id2label = {int(k): v for k, v in self.modelo.config.id2label.items()}
        self.clases = [self.id2label[i] for i in sorted(self.id2label)]

    # ------------------------------------------------------------------ prediccion
    @staticmethod
    def _normalizar(texto):
        # El modelo es "uncased" y se entreno con el texto en minusculas
        return str(texto).strip().lower()

    def probabilidades(self, texto, top=None):
        """Lista [(etiqueta, probabilidad), ...] ordenada de mayor a menor."""
        entrada = self.tokenizer(self._normalizar(texto), truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.dispositivo)
        with self.torch.no_grad():
            logits = self.modelo(**entrada).logits[0]
        probs = self.torch.softmax(logits, dim=-1).cpu().tolist()
        orden = sorted(zip(self.clases, probs), key=lambda x: x[1], reverse=True)
        return orden[:top] if top else orden

    def predecir(self, texto):
        """Devuelve (etiqueta, confianza) de la clase mas probable."""
        return self.probabilidades(texto, top=1)[0]

    def predecir_lote(self, textos):
        """Predice varias frases. Devuelve [(texto, etiqueta, confianza), ...]."""
        return [(t, *self.predecir(t)) for t in textos]

    # ------------------------------------------------------------------ salida
    @staticmethod
    def _barra(p, ancho=30):
        llenos = round(p * ancho)
        return "#" * llenos + "." * (ancho - llenos)

    def mostrar(self, texto, top=3):
        """Imprime la prediccion con barras de probabilidad."""
        resultados = self.probabilidades(texto, top=top)
        etiqueta, conf = resultados[0]
        aviso = "  (baja confianza)" if conf < 0.5 else ""
        print(f"\n  -> {etiqueta}  ({conf:.1%}){aviso}")
        ancho = max(len(e) for e, _ in resultados)
        for e, p in resultados:
            print(f"     {e:<{ancho}}  {self._barra(p)}  {p:6.1%}")

    def info(self):
        print(f"Modelo:       {self.ruta}")
        print(f"Dispositivo:  {self.dispositivo}")
        print(f"Clases ({len(self.clases)}): {', '.join(self.clases)}")

    # ------------------------------------------------------------------ consola
    def consola(self, top=3):
        """Bucle interactivo: escribe una frase y el modelo responde."""
        ayuda = ("Comandos:  /ejemplos  prueba frases de ejemplo\n"
                 "           /top N     muestra las N clases mas probables (ahora: {top})\n"
                 "           /clases    lista las clases del modelo\n"
                 "           /ayuda     muestra esta ayuda\n"
                 "           /salir     termina (tambien: salir, exit, Ctrl+C)")
        print("=" * 64)
        print(" Probador del clasificador DistilBETO")
        print("=" * 64)
        self.info()
        print()
        print(ayuda.format(top=top))
        while True:
            try:
                texto = input("\nPregunta> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nHasta luego.")
                break
            if not texto:
                continue
            comando = texto.lower()
            if comando in ("/salir", "salir", "exit", "quit", "/q"):
                print("Hasta luego.")
                break
            if comando == "/ayuda":
                print(ayuda.format(top=top))
            elif comando == "/clases":
                print(", ".join(self.clases))
            elif comando == "/ejemplos":
                for e in self.EJEMPLOS:
                    print(f"\n{e}")
                    self.mostrar(e, top=top)
            elif comando.startswith("/top"):
                partes = comando.split()
                if len(partes) == 2 and partes[1].isdigit() and int(partes[1]) > 0:
                    top = min(int(partes[1]), len(self.clases))
                    print(f"Se mostraran las {top} clases mas probables.")
                else:
                    print("Uso: /top N   (por ejemplo /top 5)")
            elif comando.startswith("/"):
                print("Comando no reconocido. Escribe /ayuda.")
            else:
                self.mostrar(texto, top=top)


def main():
    # Windows: que la consola muestre bien tildes y la letra ñ
    for flujo in (sys.stdout, sys.stdin):
        try:
            flujo.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    p = argparse.ArgumentParser(description="Prueba el clasificador fine-tuneado")
    p.add_argument("frases", nargs="*", help="frases a clasificar (sin frases = modo interactivo)")
    p.add_argument("--modelo", default=None, help=f"carpeta del modelo (por defecto {RUTA_MODELO_POR_DEFECTO})")
    p.add_argument("--top", type=int, default=3, help="clases a mostrar por frase")
    p.add_argument("--max-len", type=int, default=128, help="tokens maximos (igual que en el entrenamiento)")
    args = p.parse_args()

    try:
        probador = ProbadorClasificador(args.modelo, max_len=args.max_len)
    except FileNotFoundError as e:
        print(f"[error] {e}")
        sys.exit(1)

    if args.frases:
        probador.info()
        for frase in args.frases:
            print(f"\n{frase}")
            probador.mostrar(frase, top=args.top)
    else:
        probador.consola(top=args.top)


if __name__ == "__main__":
    main()
