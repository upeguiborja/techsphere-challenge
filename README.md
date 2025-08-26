# Biomedical Text Classification Challenge

**Integrantes:**  
Mateo Upegui Borja <mateo@0x4d.dev>  
Isabella Upegui Borja <iupeguiborja@gmail.com>

## Descripción

Este proyecto implementa un sistema completo de clasificación multi-etiqueta de textos biomédicos en categorías clínicas.

## Arquitectura de la Solución

La solución se basa en una arquitectura de dos etapas que combina un modelo de lenguaje de vanguardia para la comprensión de texto con un clasificador de machine learning tradicional para la predicción final. Este enfoque híbrido aprovecha lo mejor de ambos mundos: el poder de los transformers para capturar el significado semántico y la eficiencia de los modelos clásicos para la clasificación.

### Etapa 1: Vectorización con `NeuML/pubmedbert-base-embeddings`

El primer paso consiste en convertir el texto no estructurado (título y resumen) en una representación numérica densa y significativa (un vector).

1.  **Entrada de Texto**: Se combinan el título y el resumen del texto biomédico.
2.  **Modelo de Embeddings**: Este texto se procesa con **`NeuML/pubmedbert-base-embeddings`**. Este es un modelo de lenguaje que ha sido afinado (fine-tuned) a partir del **PubMedBERT** original. Mientras que PubMedBERT está pre-entrenado en millones de resúmenes biomédicos, `NeuML/pubmedbert-base-embeddings` está optimizado específicamente para generar embeddings de alta calidad, lo que lo hace ideal para tareas de similitud semántica y como entrada para clasificadores posteriores.
3.  **Salida (Embedding)**: El modelo genera un vector de 768 dimensiones que encapsula el significado semántico del texto. Este vector es la entrada para la siguiente etapa.

### Etapa 2: Clasificación con Support Vector Classifier (SVC)

Una vez que el texto ha sido vectorizado, el problema se reduce a una tarea de clasificación más tradicional.

1.  **Entrada de Vector**: El vector de embedding de 768 dimensiones generado por el modelo se utiliza como entrada.
2.  **Clasificador Multi-Etiqueta**: Se utiliza un **Support Vector Classifier (SVC)**, un algoritmo robusto y eficaz, para realizar la clasificación. Dado que un texto puede pertenecer a múltiples categorías simultáneamente (ej. "cardiovascular" y "hepatorenal"), el SVC está envuelto en un `MultiOutputClassifier` de Scikit-learn. Este wrapper entrena un clasificador SVC independiente para cada una de las cuatro categorías clínicas.
3.  **Salida (Predicción)**: El resultado es un vector binario que indica la pertenencia (1) o no pertenencia (0) a cada una de las categorías: neurológica, hepatorrenal, cardiovascular y oncológica.

### Selección del Modelo Final

Durante el desarrollo, se evaluaron tres algoritmos de clasificación diferentes para la Etapa 2:

1.  **K-Nearest Neighbors (KNN)**: Clasificador basado en proximidad.
2.  **Support Vector Machine (SVM)**: El **Support Vector Classifier (SVC)** fue el que demostró el mejor rendimiento, con el F1 score ponderado más alto. **Este es el modelo ganador utilizado en la API de producción.**
3.  **Multi-Layer Perceptron (MLP)**: Una red neuronal simple.

Aunque los tres modelos están disponibles en el notebook de entrenamiento, la API utiliza automáticamente el modelo SVC por ser el más preciso.

## Dependencias

### Requisitos del Sistema

- Python 3.8+
- GPU/MPS opcional (para embeddings más rápidos)
- 8GB+ RAM recomendado

### Instalación

```bash
# Clonar el repositorio
git clone <repository-url>
cd techsphere-challenge

# Instalar dependencias con uv (recomendado)
uv sync
```

### Dependencias Principales

```
fastapi>=0.104.1
uvicorn>=0.24.0
scikit-learn>=1.3.0
transformers>=4.35.0
torch>=2.0.0
polars>=0.19.0
joblib>=1.3.0
numpy>=1.24.0
```

## Estructura del Proyecto

```
techsphere-challenge/
├── README.md                              # Este archivo
├── pyproject.toml                         # Configuración del proyecto
├── dataset.csv                            # Dataset de entrenamiento
├── app.py                                # Servidor FastAPI
├── test_api.py                           # Tests de la API
├── test_data.csv                         # Datos de prueba (sin etiquetas)
├── test_data_with_labels.csv             # Datos de prueba con etiquetas para evaluación
├── models/                               # Modelos entrenados
│   ├── svm_model_YYYYMMDD_HHMMSS.joblib
│   └── metadata_*.json
├── data/
│   └── embeddings_pubmedbert.pt         # Embeddings precomputados
└── notebook.ipynb                       # Notebook del análisis y el entrenamiento
```

## Cómo Ejecutar la Solución

### 1. Entrenar los Modelos

Para entrenar los modelos simplemente ejecuta cada uno de las celdas del
[notebook](./notebook.ipynb) de análisis en orden.

### 2. Iniciar la API

```bash
# Iniciar el servidor FastAPI
python app.py
```

La API estará disponible en `http://localhost:8000`

### 3. Evaluar el Modelo con CSV

```bash
# Evaluar con archivo CSV usando la API (recomendado)
curl -X POST "http://localhost:8000/predict-csv" \
     -F "file=@test_data_with_labels.csv"

# Predicción de un solo texto
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "title": "Alzheimer disease progression",
       "abstract": "Study examining cognitive decline in patients with dementia..."
     }'

# Verificar estado de la API
curl -X GET "http://localhost:8000/"
```

### 4. Probar la API

```bash
# Ejecutar tests automáticos
python test_api.py
```

## API Endpoints

### Health Check

```bash
# Verificar estado de la API
curl -X GET "http://localhost:8000/"

# Health check detallado
curl -X GET "http://localhost:8000/health"
```

### Predicción Individual

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "title": "Alzheimer disease progression",
       "abstract": "Study examining cognitive decline in patients with dementia..."
     }'
```

### Predicción por Lotes (CSV)

```bash
# Para archivos CSV con solo title y abstract
curl -X POST "http://localhost:8000/predict-csv" \
     -F "file=@test_data.csv"
```

## Proceso de Desarrollo y Enfoques

### Enfoques Exitosos

1. **PubMedBERT**: El uso de embeddings específicos del dominio biomédico mejoró significativamente el rendimiento comparado con embeddings generales
2. **MultiOutputClassifier**: Esencial para manejar la naturaleza multi-etiqueta del problema
3. **Grid Search**: La optimización de hiperparámetros mejoró el F1 score.

### Desafíos Encontrados

1. **Dataset Desbalanceado**: Algunas categorías tenían pocos ejemplos
   - **Solución**: Validación estratificada y métricas ponderadas

2. **Textos Largos**: Algunos abstracts excedían límites de tokens
   - **Solución**: Truncamiento inteligente a 512 tokens

3. **Multi-etiqueta**: Complejidad en la evaluación y métricas
   - **Solución**: MultiOutputClassifier con métricas adaptadas

4. **Tiempo de Inferencia**: Embeddings lentos en CPU
   - **Solución**: Soporte para GPU/MPS y cache de embeddings

### Optimizaciones Implementadas

1. **Embeddings Precomputados**: Cache para entrenamiento rápido
2. **Batch Processing**: API optimizada para múltiples predicciones
3. **Model Persistence**: Evitar reentrenamiento en producción
4. **Async API**: FastAPI con soporte asíncrono

## Referencias

### PubMedBERT

- **Título**: PubMedBERT: A Pre-trained Biomedical Language Model for Biomedical Text Mining
- **Autores**: Yu Gu, Robert Tinn, Hao Cheng, Michael Lucas, Naoto Usuyama, Tristan Naumann, Hoifung Poon, and Jianfeng Gao.
- **Año**: 2020
- **Enlace**: [arXiv:2007.15779](https://arxiv.org/abs/2007.15779)

### NeuML/pubmedbert-base-embeddings

- **Modelo**: `NeuML/pubmedbert-base-embeddings`
- **Fuente**: Hugging Face Model Hub
- **Enlace**: [NeuML/pubmedbert-base-embeddings](https://huggingface.co/NeuML/pubmedbert-base-embeddings)
- **Descripción**: Un modelo afinado (fine-tuned) a partir de PubMedBERT, optimizado para generar embeddings de sentencias y textos cortos. embeddings de PubMedBERT y modelos de machine learning para predecir categorías clínicas (neurológica, hepatorrenal, cardiovascular, oncológica) basándose en títulos y resúmenes de textos biomédicos.