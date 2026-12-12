# Changelog

## [1.0.0] - 2026-02-28

### Added
- Estructura base del proyecto MLOps.
- Notebook principal de EDA (`notebooks/01_EDA_telemetria.ipynb`).
- Script de preparacion de datos (`src/data_preparation.py`).
- Script de entrenamiento base (`src/train.py`).
- API de serving con FastAPI (`src/serving.py`).
- Reporte de fase 2 (`reports/phase2_summary.md`).
- Archivos de entrega: `final_project_description.md`, `CHANGELOG.md`, `tests/test_smoke.py`.

### Notes
- Se alineo la estructura del repositorio con el template del curso.

## [1.1.0] - 2026-12-12

### Changed
- Nombres de archivos, notebooks y documentacion generalizados: sin referencias a marca, modelo ni cliente del equipo.
- Cabecera del archivo de telemetria anonimizada (fabricante, herramienta, numeros de serie y cliente).
- Notebook de carga inicial movido a `notebooks/00_carga_inicial.ipynb`; eliminado el CSV duplicado de la raiz.
