# Detección de alto consumo de combustible en equipo pesado

Proyecto MLOps end-to-end que predice eventos de alto consumo de combustible en un equipo pesado de carguío de una operación minera, a partir de telemetría del motor. Incluye preparación de datos, entrenamiento, selección de modelo y despliegue como API REST.

**Stack:** Python · pandas · scikit-learn · FastAPI · joblib  
**Resultado:** ROC AUC 0.85 · Recall 0.72 sobre la clase de alto consumo  
**Datos:** 1.245 registros de telemetría, 49 variables de entrada

---

## Por qué importa

El equipo de carguío es el que alimenta a los camiones de acarreo. Es el cuello de botella del ciclo de carguío y acarreo: si consume de más, sube el costo por tonelada de toda la operación, no solo el de ese equipo.

El sobreconsumo rara vez aparece solo. Suele venir acompañado de una condición que conviene detectar temprano:

- Inyector con fuga o atomización deficiente
- Filtro de aire o de combustible obstruido
- Presión de admisión o turbo fuera de rango
- Presión del riel de combustible inestable
- Operación en régimen ineficiente: rpm altas con baja carga útil, o ralentí excesivo
- Temperaturas elevadas de refrigerante, aceite o aire de admisión
- Desgaste de componentes o calibración no óptima

Detectar el evento de consumo permite revisar el equipo antes de que la condición se convierta en una falla.

---

## El problema de machine learning

Clasificación binaria.

**Variable objetivo (`Y`):** `High_Consumption`, construida con el percentil 90 del índice de combustible instantáneo. Se marca como alto consumo el 10% de registros con mayor consumo del periodo.

**Variables de entrada (`X`):** 49 variables operativas del motor — rpm, temperaturas, presiones, carga neta, posición del acelerador.

**Control de leakage:** la variable de combustible instantáneo se usa únicamente para construir `Y` y se elimina de `X` antes de entrenar. La lista exacta de features de producción está versionada en `artifacts/meta/feature_columns.joblib`.

### Variables clave y su lectura operativa

| Variable | Qué representa | Señal de alerta |
| --- | --- | --- |
| `Índice de Combustible Instantáneo [gph]` | Consumo instantáneo | Sube sin mayor producción → costo por tonelada al alza |
| `Velocidad del Motor [rpm]` | Régimen del motor | RPM altas sostenidas sin carga productiva |
| `Por Ciento de Pedal del Acelerador [%]` | Demanda de potencia del operador | Aceleración alta con bajo avance |
| `Carga Neta Porcentual [%]` | Carga efectiva del motor | Baja carga con alto consumo = desperdicio |
| `Temperatura del Refrigerante [F]` | Estado térmico del enfriamiento | Temperatura alta sostenida |
| `Temperatura de Aceite del Motor [F]` | Estado térmico de lubricación | Sobretemperatura degrada eficiencia y vida útil |
| `Presión de Aceite del Motor [psi]` | Salud de lubricación | Fuera de rango: desgaste o riesgo mecánico |
| `Presión del Riel de Combustible [psi]` | Calidad de alimentación | Inestabilidad apunta a inyectores |
| `Temp. Aire de Admisión del Turbo [F]` | Eficiencia de admisión | Aire caliente reduce eficiencia de combustión |

---

## Resultados

Se evaluaron dos modelos base, ambos con `class_weight="balanced"` por el desbalance del target (10% de clase positiva por construcción).

| Métrica | Logistic Regression (campeón) |
| --- | ---: |
| ROC AUC | **0.8518** |
| Recall (clase 1) | **0.7200** |
| Accuracy | 0.7671 |
| Precision (clase 1) | 0.2609 |
| F1 (clase 1) | 0.3830 |

**Cómo leer estos números.** El modelo está deliberadamente sesgado hacia el recall: detecta 72 de cada 100 eventos reales de alto consumo, a costa de una precisión baja. En mantenimiento esa es la decisión correcta en un baseline — una falsa alarma cuesta una revisión; un evento no detectado puede costar un componente. El ROC AUC de 0.85 indica que la señal existe y es separable; la precisión es el parámetro a ajustar moviendo el umbral de decisión, no un defecto del modelo.

---

## Arquitectura del proyecto

```text
data/
  raw/          # telemetría cruda
  processed/    # datos limpios listos para EDA
  features/     # dataset final de entrenamiento
src/
  data_preparation.py   # limpieza, normalización de columnas, construcción del target
  train.py              # entrenamiento, comparación de modelos, exportación de artefactos
  serving.py            # API REST con FastAPI
artifacts/
  models/       # modelo serializado
  meta/         # columnas de entrada y métricas
notebooks/
  00_carga_inicial.ipynb  # lectura del archivo de telemetría
  01_EDA_telemetria.ipynb # análisis exploratorio
reports/
tests/
```

---

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/data_preparation.py     # raw → processed → features
python src/train.py                # entrena y exporta artefactos
uvicorn src.serving:app --port 8000
```

Documentación interactiva de la API en `http://127.0.0.1:8000/docs`.

### Endpoints

`GET /health` — estado del servicio

`POST /predict` — inferencia

```json
{ "prediction": 1, "probability_high_consumption": 0.8142 }
```

---

## Limitaciones

Son reales y conviene nombrarlas:

- Los datos corresponden a una extracción histórica puntual de un solo equipo (captura del 23/07/2024). No hay validación temporal ni sobre otras unidades de la flota.
- Baseline sin ajuste de hiperparámetros ni calibración del umbral de decisión.
- La precisión de 0.26 en la clase positiva hace que el modelo sirva hoy como filtro de atención, no como disparador automático de orden de trabajo.

## Siguientes pasos

1. Calibrar el umbral de decisión contra el costo real de falsa alarma versus evento perdido.
2. Ingeniería de variables sobre ventanas temporales (medias móviles, tasas de cambio) en lugar de registros instantáneos.
3. Validación temporal y extensión al resto de la flota.
4. Ingesta continua en Databricks con scoring en streaming y monitoreo de drift.
5. CI/CD para reentrenamiento programado.

---

## Autor

**Walter Orlando Vivanco Palacios** — Ingeniero Industrial, Supervisor de Confiabilidad y Planeamiento de Mantenimiento Mina. Maestría en Data Science (UNI, en curso). Lean Six Sigma Black Belt.

Este proyecto nace de 20 años trabajando con las máquinas de las que salen estos datos.

[LinkedIn](https://www.linkedin.com/in/walter-orlando-vivanco-palacios)
