# Clasificador de Prioridad de Incidentes con Redes Neuronales

Este proyecto es un ejemplo sencillo de cómo utilizar una red neuronal para clasificar la prioridad (Baja, Media o Alta) de incidentes urbanos reportados por ciudadanos.

El modelo de Inteligencia Artificial aprende a asignar una prioridad basándose en múltiples factores del reporte, no solo en el texto.

## Descripción del Script `redesNeuronales.py`

El script `redesNeuronales.py` realiza los siguientes pasos:

1.  **Carga de Datos**: Simula un conjunto de datos de ejemplo con diferentes tipos de información:
    *   `reporte_texto`: El texto descriptivo del incidente.
    *   `categoria`: El tipo de incidente (ej. 'Alumbrado', 'Vialidad').
    *   `ubicacion`: La zona del incidente (ej. 'Avenida Principal').
    *   `hora`: La hora del día (0-23).
    *   `dia`: Si fue en día de semana o fin de semana.

2.  **Preprocesamiento**: Convierte todos los datos de entrada a un formato puramente numérico que la red neuronal pueda entender.
    *   El texto se vectoriza (se convierte en números que representan palabras).
    *   Las categorías se codifican en formato *one-hot*.
    *   Los valores numéricos (como la hora) se normalizan.

3.  **Construcción del Modelo**: Define una red neuronal simple utilizando `TensorFlow` y `Keras` con:
    *   Una capa de entrada.
    *   Dos capas ocultas para encontrar patrones.
    *   Una capa de salida con 3 neuronas (una para cada nivel de prioridad).

4.  **Entrenamiento**: Entrena el modelo con los datos de ejemplo, ajustando sus parámetros internos para que aprenda a asociar las características de un incidente con su prioridad correcta.

5.  **Predicción**: Una vez entrenado, el script utiliza el modelo para predecir la prioridad de un nuevo incidente que nunca antes había visto, demostrando su capacidad de generalización.

## Requisitos

Para ejecutar este script, necesitas tener instaladas las siguientes bibliotecas de Python:

*   `tensorflow`
*   `scikit-learn`
*   `pandas`
*   `numpy`

## Instalación

Puedes instalar todas las dependencias ejecutando el siguiente comando en tu terminal:

```bash
pip install tensorflow scikit-learn pandas numpy
```

## Cómo Ejecutar el Script

1.  Abre una terminal.
2.  Navega hasta el directorio donde se encuentra el archivo `redesNeuronales.py`.
3.  Ejecuta el siguiente comando:

```bash
python redesNeuronales.py
```

La salida mostrará el proceso de entrenamiento y, al final, la predicción de prioridad para un nuevo incidente de ejemplo.
