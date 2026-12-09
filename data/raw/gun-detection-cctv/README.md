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

`data.yaml` debe declarar las clases del proyecto:

```yaml
nc: 2
names: ['Handgun', 'Handgunrotation']
```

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
- **Clases:** `Handgun`, `Handgunrotation` (pistolas; no incluye armas blancas)

## Nota sobre Git

Las imágenes, etiquetas y `data.yaml` **no se versionan** (ver `.gitignore`);
solo este `README.md` se mantiene en el repositorio. El dataset se descarga o
se copia localmente en cada máquina.
