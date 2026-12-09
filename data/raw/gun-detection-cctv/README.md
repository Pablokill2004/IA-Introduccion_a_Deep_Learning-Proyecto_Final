# Gun Detection CCTV — dataset local

Carpeta reservada para el dataset de detección de armas usado por `02_CNN.ipynb`.
Sigue la misma convención que `data/raw/bike-sharing-demand/` (notebook `03_RNN.ipynb`).

## Estructura esperada

```text
data/raw/gun-detection-cctv/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

`data.yaml` debe declarar la clase del export de la versión 1:

```yaml
nc: 1
names: ['Handgun']
```

> El proyecto de Roboflow lista también `Handgunrotation`, pero la **versión 1**
> descargada exporta una sola clase (`nc: 1`). El notebook se adapta al
> `data.yaml` real y no asume un número fijo de clases.

## Tamaño del export

| Split | Imágenes | Cajas |
|---|---:|---:|
| train | 3.121 | 3.054 |
| val | 684 | 672 |
| test | 631 | 850 |

Algunas imágenes (p. ej. `mock_attack_empty_frame*`) tienen etiqueta vacía: son
**frames negativos** sin arma, útiles para reducir falsos positivos.

## Cómo obtenerlo

La opción recomendada es dejar que el notebook lo descargue solo: con
`DATASET_SOURCE = "auto"` busca `data/raw/gun-detection-cctv/data.yaml` y, si no
existe, descarga el proyecto de Roboflow en esta misma carpeta.

También se puede descargar manualmente:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="TU_API_KEY")
project = rf.workspace("sc19sjjd-leeds-ac-uk").project("gun-detection-cctv-br07f")
dataset = project.version(1).download("yolov7", location="data/raw/gun-detection-cctv")
```

Si ya tienes el dataset en otro sitio, copia su contenido aquí o apunta
`DATASET_SOURCE = "local"` a la carpeta que contenga `data.yaml`.

## Fuente y licencia

- **Roboflow Universe:** `sc19sjjd-leeds-ac-uk/gun-detection-cctv-br07f`
- **Licencia:** CC BY 4.0
- **Clases del export:** `Handgun` (pistolas; no incluye armas blancas)

## Nota sobre Git

Las imágenes, etiquetas y `data.yaml` **no se versionan** (ver `.gitignore`);
solo este `README.md` se mantiene en el repositorio. El dataset se descarga o
se copia localmente en cada máquina.
