# Me Verifier - Sistema de Verificación Facial

Un sistema de verificación facial que reconoce tu propio rostro ("yo" vs "no-yo") utilizando embeddings faciales preentrenados y un clasificador binario, expuesto como una API REST.

## Objetivo

Entrenar un verificador facial binario ("yo" vs "no-yo") usando embeddings faciales preentrenados y publicar un endpoint REST POST `/verify` que recibe una imagen y responde con un JSON con la decisión y el puntaje de confianza.

## Requisitos

- Python 3.11+
- PyTorch
- facenet-pytorch (para embeddings faciales)
- scikit-learn (para el clasificador)
- Flask
- Pillow, numpy, joblib

## Inicio Rápido

### 1. Configuración

```bash
# Clonar el repositorio
cd me-verifier

# Crear entorno virtual
python3.11 -m venv venv
source venv/bin/activate 

# Instalar dependencias
pip install -r requirements.txt

# Copiar archivo de entorno
cp .env.example .env
```

### 2. Preparar tus Datos

#### Agregar tus Fotos
Coloca 40-50 fotos tuyas en `data/me/`:
- Variar condiciones de iluminación
- Diferentes fondos
- Varios ángulos (frontal, perfil 3/4)
- Con/sin accesorios (gafas)
- Diferentes expresiones

#### Agregar Fotos Negativas
Coloca 200-400 fotos de otras personas en `data/not_me/`:

**Nota:** Para pruebas, puedes usar imágenes de muestra de conjuntos de datos públicos. Aquí hay opciones que funcionan:


**Script Python para Descargar desde Unsplash API**
```bash
# Requiere clave API de Unsplash (gratis en https://unsplash.com/developers)
python scripts/download_unsplash.py API_KEY
# O ejecutar sin argumentos para ver la guía de descarga manual
```

### 3. Procesar Imágenes

#### Paso 1: Recortar Rostros
```bash
python scripts/crop_faces.py
```
Este script:
- Detecta rostros usando MTCNN
- Recorta y normaliza a 160×160
- Guarda rostros recortados en `data/cropped/me/` y `data/cropped/not_me/`

#### Paso 2: Generar Embeddings
```bash
python scripts/embeddings.py
```
Este script:
- Procesa rostros recortados a través de InceptionResnetV1
- Genera embeddings de 512 dimensiones
- Guarda embeddings en `data/embeddings/embeddings.npy` y etiquetas en `data/embeddings/labels.csv`

### 4. Entrenar Modelo

```bash
python train.py
```
Este script:
- Divide datos en conjuntos de entrenamiento/validación
- Entrena un clasificador de Regresión Logística
- Guarda el modelo en `models/model.joblib` y el escalador en `models/scaler.joblib`
- Genera métricas en `reports/metrics.json`

### 5. Evaluar Modelo

```bash
python evaluate.py
```
Este script:
- Genera matriz de confusión, curva ROC, curva PR
- Encuentra umbral óptimo
- Guarda visualizaciones en `reports/`
- Guarda resultados de evaluación en `reports/evaluation_results.json`

### 6. Ejecutar API

#### Modo Desarrollo
```bash
python api/app.py
```

### 7. Probar API

#### Verificación de Salud
```bash
curl http://localhost:5000/healthz
```

#### Verificar Rostro
```bash
curl -F "image=@ruta/a/tu/imagen.jpg" http://localhost:5000/verify
```

**Respuesta de Ejemplo:**
```json
{
  "model_version": "me-verifier-v1",
  "is_me": true,
  "score": 0.93,
  "threshold": 0.75,
  "timing_ms": 28.7
}
```

## Estructura del Proyecto

```
me-verifier/
├── api/
│   └── app.py              # API Flask (/healthz, /verify)
├── models/
│   ├── model.joblib        # Clasificador entrenado
│   └── scaler.joblib       # Escalador de características
├── data/
│   ├── me/                 # Tus fotos (sin procesar)
│   ├── not_me/             # Fotos negativas (sin procesar)
│   ├── cropped/            # Rostros recortados
│   │   ├── me/
│   │   └── not_me/
│   └── embeddings/         # Embeddings generados
├── scripts/
│   ├── crop_faces.py       # Detección y recorte facial
│   ├── embeddings.py       # Generación de embeddings
│   ├── run_gunicorn.sh     # Script de inicio Gunicorn
│   └── download_sample_data.py  # Ayudante para datos de muestra
├── reports/                # Métricas y visualizaciones de evaluación
├── tests/
│   └── test_api.py         # Pruebas de API
├── train.py                # Script de entrenamiento
├── evaluate.py             # Script de evaluación
├── .env.example            # Plantilla de variables de entorno
├── requirements.txt        # Dependencias de Python
└── README.md              # Este archivo
```

## Configuración

Edita el archivo `.env` para configurar:

```env
MODEL_PATH=models/model.joblib
SCALER_PATH=models/scaler.joblib
THRESHOLD=0.75              # Umbral de decisión
PORT=5000
HOST=0.0.0.0
MAX_MB=10                   # Tamaño máximo de carga
MODEL_VERSION=me-verifier-v1
```

## Endpoints de API

### GET /healthz
Endpoint de verificación de salud.

**Respuesta:**
```json
{
  "status": "healthy",
  "model_version": "me-verifier-v1",
  "device": "cpu"
}
```

### POST /verify
Verifica si la imagen cargada contiene "yo".

**Solicitud:**
- Content-Type: `multipart/form-data`
- Campo: `image` (archivo JPEG o PNG)

**Respuesta (200):**
```json
{
  "model_version": "me-verifier-v1",
  "is_me": true,
  "score": 0.93,
  "threshold": 0.75,
  "timing_ms": 28.7
}
```

**Respuesta (400 - No se detectó rostro):**
```json
{
  "error": "No face detected in image",
  "detection_confidence": 0.45
}
```

**Respuesta (400 - Tipo de archivo inválido):**
```json
{
  "error": "solo image/jpeg o image/png"
}
```

## Pruebas

Ejecutar pruebas:
```bash
pytest tests/test_api.py -v
```

## Rendimiento

El sistema utiliza:
- **Detección Facial**: MTCNN (de facenet-pytorch)
- **Modelo de Embedding**: InceptionResnetV1 preentrenado en VGGFace2
- **Clasificador**: Regresión Logística con regularización L2
- **Umbral**: Configurable (por defecto: 0.75)

Tiempo de inferencia típico: 20-50ms por imagen (CPU).

## Privacidad y Ética

- Este sistema procesa imágenes faciales localmente
- No se envían datos a servicios externos
- Usar de manera responsable y con consentimiento
- Considerar regulaciones GDPR/privacidad al desplegar
- Ser transparente sobre la recopilación y uso de datos

## Resumen del Flujo de Trabajo

1. **Recopilación de Datos**: Reunir 40-50 fotos tuyas + 200-400 de otros
2. **Detección Facial**: `scripts/crop_faces.py` → rostros recortados
3. **Generación de Embeddings**: `scripts/embeddings.py` → embeddings
4. **Entrenamiento**: `train.py` → modelo entrenado
5. **Evaluación**: `evaluate.py` → métricas y visualizaciones
6. **Despliegue**: `api/app.py` → API REST