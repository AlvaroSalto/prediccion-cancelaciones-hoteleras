# Predicción de cancelaciones de reservas hoteleras

Proyecto de Aprendizaje Automático de **Laura Luaces y Alvaro Salto** (Universidad de Costa Rica). El objetivo es predecir, en el momento de la reserva, si una reserva de hotel será cancelada. Se usa el conjunto público *Hotel Booking Demand* y la metodología CRISP-ML(Q). Este repositorio contiene todo lo necesario para reproducir los resultados del artículo *Predicting Hotel Booking Cancellations at Booking Time: Overfitting, Temporal Validation and Model Maintenance*.

## Resultados principales

| Evaluación | Modelo | AUC-ROC | Sensibilidad | Especificidad | Precisión |
|---|---|---|---|---|---|
| Entrena hasta 2016, evalúa 2017 | **Ensemble regresión logística + random forest** | **0.851** | **0.623** | 0.855 | 0.669 |
| Entrena hasta 2016, evalúa 2017 | Random forest original | 0.825 | 0.495 | 0.899 | 0.698 |
| Prueba aleatoria (17,328 reservas) | Ensemble | 0.877 | 0.690 | 0.858 | 0.650 |
| Prueba aleatoria (17,328 reservas) | Random forest original | 0.908 | 0.696 | 0.897 | 0.722 |

En una simulación de 2017, reentrenar el modelo y recalibrar el umbral cada mes sube la sensibilidad media de 0.618 a 0.724. Todas las cifras, con sus intervalos de confianza, están en `resultados/metricas.json`. El cuaderno 07 revisa la posible fuga de información del país y de las plazas de estacionamiento (`resultados/verificacion_pais.json`).

## Estructura

```
├── articulo/                 Artículo en formato IEEE (LaTeX, PDF y Word)
├── cuadernos/                Un cuaderno Jupyter por fase, ejecutado y con sus salidas
│   ├── 01_preparacion_datos.ipynb         Fase 2: limpieza, fuga de información, duplicados, Pipeline
│   ├── 02_modelado.ipynb                  Fase 3: modelos y búsqueda con validación cruzada aleatoria
│   ├── 03_evaluacion.ipynb                Fase 4: evaluación del random forest
│   ├── 04_revision_modelado.ipynb         Fase 3b: sobreajuste y validación temporal; elección del ensemble
│   ├── 05_evaluacion_final.ipynb          Fase 4b: evaluación final con intervalos de confianza
│   ├── 06_despliegue_monitoreo.ipynb      Fase 5: simulación de mantenimiento, monitoreo y ficha del modelo
│   └── 07_verificacion_fuga_pais.ipynb    Revisión de la posible fuga por el país y el estacionamiento
├── datos/                    Aquí va hotel_bookings.csv (no se incluye; ver abajo)
├── figuras/                  Figuras del artículo
├── poster/                   Póster presentado (PDF)
├── resultados/               metricas.json (cifras del artículo) y verificacion_pais.json
├── scripts/
│   ├── resultados_articulo.py       Regenera las cifras y las figuras del artículo
│   └── verificacion_pais.py         Revisa la posible fuga por el país y el estacionamiento
├── preprocesamiento.py       Funciones de preparación de datos y definición de los modelos
└── requirements.txt
```

## Cómo reproducir los resultados

1. **Entorno.** Con Python 3.13 o superior:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # En Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Datos.** Descargue `hotel_bookings.csv` de [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (o la misma tabla publicada como `hotels.csv` en [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11)) y guárdelo como `datos/hotel_bookings.csv`. El archivo debe tener 119,390 filas y 32 columnas.
3. **Cifras y figuras del artículo** (unos 10 minutos con 2 núcleos):
   ```bash
   python scripts/resultados_articulo.py
   python scripts/verificacion_pais.py
   ```
4. **Cuadernos.** Ejecútelos en orden desde la carpeta `cuadernos/`. El cuaderno 04 guarda en `cuadernos/modelos/` la configuración que usan el 05 y el 06; si no existe, esos cuadernos usan los mismos valores escritos en su código.
5. **Artículo.**
   ```bash
   cd articulo && pdflatex articulo.tex && pdflatex articulo.tex
   ```

Todo proceso aleatorio usa la semilla 42, y la partición entrenamiento/prueba es estratificada 80/20. Cada cuaderno comprueba al empezar que obtiene las mismas 86,638 reservas y la misma partición (69,310 / 17,328).

## Hardware usado

Entorno en la nube con 2 núcleos de CPU y 7 GB de RAM, sin GPU.

## Datos y licencia

Los datos son de Antonio, N., de Almeida, A. y Nunes, L. (2019), *Hotel booking demand datasets*, Data in Brief, 22, 41–49. No se redistribuyen en este repositorio; consulte la licencia de la fuente antes de usarlos. El código se publica con la licencia MIT (archivo `LICENSE`).
