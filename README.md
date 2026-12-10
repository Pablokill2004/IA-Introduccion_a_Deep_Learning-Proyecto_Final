# Proyecto Final — Introducción a Deep Learning

Implementación de tres arquitecturas de deep learning sobre datasets reales: un **MLP** para clasificación tabular, una **CNN** para detección de objetos en imágenes de vigilancia y una **LSTM** para pronóstico de series temporales. Cada notebook cubre el ciclo completo: exploración de datos, preprocesamiento, entrenamiento, evaluación, análisis de errores y exportación del modelo.

| | |
|---|---|
| **Autor** | Pablo · [@Pablokill2004](https://github.com/Pablokill2004) |
| **Curso** | Introducción a Deep Learning |
| **Stack** | Python · PyTorch · Ultralytics · scikit-learn · pandas · Matplotlib · ONNX Runtime |

## Objetivos

- Implementar y entrenar tres arquitecturas fundamentales: MLP, CNN y RNN/LSTM.
- Trabajar con datos tabulares, imágenes y series temporales, aplicando el preprocesamiento adecuado a cada tipo de dato.
- Evaluar con métricas alineadas al problema (accuracy/F1, MAE/RMSE/R², mAP/Recall) y analizar los errores, no solo el resultado global.
- Mantener experimentos reproducibles: semillas fijas, splits explícitos y checkpoints del mejor modelo.
- Llevar los modelos a un formato de despliegue (joblib, PyTorch, ONNX) y documentar las decisiones técnicas.

## Modelos y resultados

| # | Notebook | Tarea | Dataset | Arquitectura | Resultado principal |
|---|---|---|---|---|---|
| 1 | [`01_MLP.ipynb`](01_MLP.ipynb) | Clasificación de compromiso de jugadores (3 clases) | Online Gaming Behavior · 40.034 filas × 13 columnas | MLP `21 → 256 → 128 → 64 → 3` | **91,19 %** accuracy en test · F1 macro **0,908** |
| 2 | [`02_CNN.ipynb`](02_CNN.ipynb) | Detección de armas en CCTV | Gun Detection CCTV · 4.436 imágenes · 4.576 cajas | YOLOv8n + Transfer Learning (COCO) | **mAP50 92,91 % (val) · 25,62 % (test)** |
| 3 | [`03_RNN.ipynb`](03_RNN.ipynb) | Pronóstico de demanda horaria de bicicletas | Bike Sharing Demand · 10.886 horas | LSTM `24 h × 14 features → 64 → 1` | **MAE 41,40** · **R² 0,913** (persistencia: MAE 89,09 · R² 0,622) |

> **Nota sobre el CNN:** el modelo se entrenó en **Google Colab (T4)** con 30 épocas de backbone congelado + 10 de fine-tuning (`imgsz=640`, `batch=16`, `seed=42`). En validación alcanza mAP50 **92,91 %**; en test cae a **25,62 %** porque el split de test es 91 % `mock_attack`, un dominio no presente en train/val. El notebook `02_CNN.ipynb` incluye esa ejecución completa con outputs; los pesos y la exportación ONNX se generan localmente y no se versionan.

## Estructura del repositorio

```text
.
├── 01_MLP.ipynb
├── 02_CNN.ipynb
├── 03_RNN.ipynb
├── data/
│   └── raw/
│       ├── bike-sharing-demand/
│       │   └── train.csv
│       ├── online-game-behavior/
│       │   └── online_gaming_behavior_insights.csv
│       └── gun-detection-cctv/
│           └── README.md          # imágenes y etiquetas no versionadas
├── .gitignore
└── README.md
```

Los pesos (`*.pt`), artefactos (`*.joblib`), exportaciones (`*.onnx`) y el dataset de imágenes de CCTV se generan o descargan localmente y quedan excluidos por `.gitignore`.

## Notebooks

### 01 — MLP: compromiso de jugadores

- **Dataset:** `data/raw/online-game-behavior/online_gaming_behavior_insights.csv` (Kaggle).
- **Preprocesamiento:** split 70/15/15 antes de escalar y codificar; `StandardScaler` + `OneHotEncoder` ajustados solo con train; 21 features finales.
- **Modelo:** 3 capas ocultas con `BatchNorm`, `ReLU` y `Dropout(0.3)`; `AdamW`, `ReduceLROnPlateau` y 40 épocas.
- **Resultados:** accuracy test **0,9119**; F1 macro **0,9077**; brecha train-val ≈ 0,9 puntos.
- **Análisis:** matriz de confusión, reporte por clase y ejemplos de errores.

### 02 — CNN: detección de armas en CCTV

- **Dataset:** `data/raw/gun-detection-cctv/` (Roboflow, CC BY 4.0). El notebook lo descarga automáticamente si no existe.
- **Datos verificados:** 4.436 imágenes (3.121 train / 684 val / 631 test), 4.576 cajas, 1 clase (`Handgun`). Mediana del lado de caja: **26,1 px**, por lo que predominan los objetos pequeños.
- **Modelo:** YOLOv8n preentrenado en COCO; backbone CSPDarknet congelado en la fase 1 y fine-tuning completo en la fase 2.
- **Pipeline:** aumentos para CCTV (`hsv_v=0.45`, `scale=0.5`, `mosaic=1.0`), `seed=42`, `best.pt`, curvas de loss/mAP, PR, matriz de confusión y comparación de umbrales `conf=0.50` vs `0.25`.
- **Despliegue:** exportación ONNX, inferencia con `onnxruntime` y filtro de **N frames consecutivos** para reducir falsas alarmas.
- **Evidencia:** `02_CNN.ipynb` incluye la ejecución completa en Colab (T4) con outputs.

#### Resultados de la ejecución

`02_CNN.ipynb` incluye la ejecución completa en **Google Colab (T4)** con outputs (entrenamiento, curvas, matriz de confusión y análisis de errores). Una ejecución previa en una **RTX 4050 local** dio resultados consistentes:

| Ejecución | GPU | mAP50 (val) | mAP50-95 (val) | mAP50 (test) | mAP50-95 (test) | Precision (test) | Recall (test) |
|---|---|---:|---:|---:|---:|---:|---:|
| Colab | T4 | 92,91 % | 52,94 % | 25,62 % | 8,55 % | 53,17 % | 25,41 % |
| Local | RTX 4050 | 91,61 % | 52,46 % | 23,22 % | 7,31 % | 41,76 % | 26,91 % |

**Brecha de dominio:** train/val combinan `mgd_custom`, `mgd_varying`, `gmd_*` y `youtube`; el test es 91 % `mock_attack` + 9 % `mock_attack_empty`. El modelo no ha visto ese escenario, por lo que el mAP de test cae con fuerza en ambas ejecuciones. Es un resultado real y una limitación importante para producción: validar en el mismo dominio no garantiza generalización.

**Experimento de umbrales (test, Colab T4):**

| Umbral | TP | FP | FN | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| `conf=0.50` | 72 | 14 | 778 | 8,50 % | 83,70 % |
| `conf=0.25` | 152 | 75 | 698 | 17,90 % | 67,00 % |

Bajar el umbral de `0.50` a `0.25` **sube el Recall de 8,50 % a 17,90 % y reduce los FN de 778 a 698**, confirmando el trade-off que motiva el proyecto; sin embargo, en este dominio nuevo el modelo aún pierde la mayoría de las armas. La siguiente mejora debe ser **domain adaptation** (incluir escenas tipo `mock_attack` en entrenamiento), no solo bajar el umbral.

### 03 — LSTM: demanda horaria de bicicletas

- **Dataset:** `data/raw/bike-sharing-demand/train.csv` (Kaggle).
- **Preprocesamiento:** split temporal 70/15/15, escalado ajustado solo con train y ventanas de 24 horas con 14 variables.
- **Modelo:** LSTM de 2 capas y 64 unidades ocultas; `HuberLoss`, `Adam`, 60 épocas con reducción de learning rate.
- **Resultados:** MAE test **41,40**, RMSE **63,47** y R² **0,913**, frente a la persistencia (MAE 89,09, R² 0,622).
- **Análisis:** curvas de entrenamiento, predicción vs. realidad y comparación contra el baseline.

## Cómo ejecutar

```bash
git clone https://github.com/Pablokill2004/IA-Introduccion_a_Deep_Learning-Proyecto_Final.git
cd IA-Introduccion_a_Deep_Learning-Proyecto_Final

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install numpy pandas matplotlib seaborn scikit-learn torch joblib ultralytics roboflow onnxruntime pyyaml
jupyter lab
```

- Abrir cada notebook y ejecutarlo de principio a fin. Todos fijan `seed=42`.
- **01_MLP** y **03_RNN** usan los CSV incluidos en `data/raw/`.
- **02_CNN** detecta si el dataset existe en `data/raw/gun-detection-cctv/`; si no, lo descarga de Roboflow. Requiere una API key en `ROBOFLOW_API_KEY` (Colab: **Secrets**; local: variable de entorno); el notebook nunca la guarda. La ejecución de referencia es la de Google Colab (T4), incluida en el notebook; también es reproducible localmente (RTX 4050, resultados consistentes).
- Los pesos y artefactos se guardan localmente (raíz del proyecto o `runs/` según el notebook) y no se versionan.

## Decisiones técnicas

- **Sin fuga de datos:** el split y el ajuste de escaladores/encoders se hacen antes de transformar.
- **Métricas según el problema:** accuracy y F1 para clasificación; MAE, RMSE y R² con baseline para regresión; mAP, Recall y matriz de confusión para detección.
- **Reproducibilidad:** semillas globales, configuraciones explícitas y checkpoints del mejor modelo.
- **Análisis de errores:** además de las métricas globales, se visualizan predicciones correctas e incorrectas y se explica el porqué de los fallos.
- **Entrega de modelos:** `joblib` para el preprocesamiento, `best.pt` para PyTorch y `ONNX` para despliegue en CPU/edge.

## Limitaciones y próximos pasos

- El dataset del MLP es observacional, por lo que las relaciones aprendidas pueden no transferirse a otras plataformas.
- El dataset de CCTV contiene una sola clase (`Handgun`) y no incluye armas blancas. Además, el split de test (91 % `mock_attack`) es un dominio no visto: el mAP50 cae de ~93 % en validación a ~25 % en test, lo que evidencia la brecha de dominio.
- El modelo de demanda usa una única serie histórica; no incorpora variables externas como clima o eventos.
- Próximas mejoras: *domain adaptation* para el CNN (escenas tipo `mock_attack` en entrenamiento), búsqueda de hiperparámetros, calibración de umbrales, más datos, *tracking* temporal y cuantización/TensorRT para edge.

## Entregables

- Tres notebooks ejecutables y documentados: `01_MLP.ipynb`, `02_CNN.ipynb`, `03_RNN.ipynb`.
- Datasets tabulares incluidos en `data/raw/` y dataset de imágenes descargable desde Roboflow.
- Artefactos reproducibles: checkpoints, preprocesadores y exportaciones ONNX.
- Este README con objetivos, resultados, rutas, instrucciones y limitaciones.

## Créditos

- **Online Gaming Behavior Insight** — Rabie El Kharoua (Kaggle).
- **Bike Sharing Demand** — Kaggle.
- **Gun Detection CCTV** — Roboflow Universe, licencia CC BY 4.0.
- **Frameworks:** PyTorch, Ultralytics YOLOv8, scikit-learn, pandas, Matplotlib, ONNX Runtime.
