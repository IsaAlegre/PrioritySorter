# --- 1. Importar las bibliotecas necesarias ---
import numpy as np
import tensorflow as tf 
from tensorflow.keras.layers import Dense, Input, concatenate
from tensorflow.keras.models import Sequential, Model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("Bibliotecas importadas correctamente.")

# --- 2. Crear un conjunto de datos de ejemplo (simulando datos reales) ---
# En un caso real, esto vendría de una base de datos con miles de registros.
data = {
    'reporte_texto': [
        "Poste de luz caido echando chispas en la avenida principal",
        "Fuga de gas peligrosa en zona residencial",
        "Accidente de trafico con heridos en el cruce",
        "El contenedor de basura de mi cuadra esta lleno hace una semana",
        "La luz de la plaza parpadea y la zona queda oscura",
        "Hay un bache grande en una calle muy transitada",
        "Pintaron un graffiti en la pared del parque",
        "La acera tiene una baldosa rota y es molesto caminar",
        "Hay un pequeño bache en una calle secundaria sin mucho trafico"
    ],
    'categoria': [
        'Alumbrado', 'Servicios', 'Vialidad', 'Residuos', 'Alumbrado', 
        'Vialidad', 'Vandalismo', 'Vialidad', 'Vialidad'
    ],
    'ubicacion': [
        'Avenida Principal', 'Zona Residencial', 'Avenida Principal', 'Zona Residencial', 'Parque',
        'Avenida Principal', 'Parque', 'Zona Residencial', 'Calle Secundaria'
    ],
    'hora': [22, 15, 8, 12, 21, 18, 16, 10, 14], # Hora del día (0-23)
    'dia': [
        'Dia de semana', 'Dia de semana', 'Dia de semana', 'Fin de semana', 'Fin de semana',
        'Dia de semana', 'Fin de semana', 'Dia de semana', 'Fin de semana'
    ]
}

# Etiquetas de prioridad correspondientes (nuestras "respuestas correctas")
# 0: Baja, 1: Media, 2: Alta
prioridades = np.array([2, 2, 2, 1, 1, 1, 0, 0, 0])

print("\n--- Datos de ejemplo ---")
for i in range(len(data['reporte_texto'])):
    print(f"Reporte: '{data['reporte_texto'][i]}' -> Prioridad: {prioridades[i]}")

# --- 3. Preprocesamiento de los Datos ---

# Convertir las características a un formato que la red neuronal pueda entender.
# Usaremos un ColumnTransformer para aplicar diferentes transformaciones a diferentes columnas.

# El texto se convertirá en un vector de conteo de palabras.
text_processor = CountVectorizer()

# Las características categóricas (categoría, ubicación, día) se convertirán en One-Hot vectors.
categorical_processor = OneHotEncoder(handle_unknown='ignore')

# Las características numéricas (hora) se escalarán para que tengan media 0 y desviación estándar 1.
numeric_processor = StandardScaler()

# Combinamos los procesadores
preprocessor = ColumnTransformer(
    transformers=[
        ('texto', text_processor, 'reporte_texto'),
        ('categorico', categorical_processor, ['categoria', 'ubicacion', 'dia']),
        ('numerico', numeric_processor, ['hora'])
    ],
    remainder='passthrough' # Dejar pasar otras columnas si las hubiera
)

# Creamos un DataFrame de pandas para facilitar el manejo
import pandas as pd
df = pd.DataFrame(data)

# Aplicamos el preprocesamiento a nuestros datos
X_procesado = preprocessor.fit_transform(df).toarray()

# Codificar las etiquetas de prioridad (de 0, 1, 2 a un formato categórico)
# [1, 0, 0] -> Baja
# [0, 1, 0] -> Media
# [0, 0, 1] -> Alta
priority_encoder = OneHotEncoder(sparse_output=False)
y_prioridades = priority_encoder.fit_transform(prioridades.reshape(-1, 1))

print("\n--- Preprocesamiento ---")
print("Forma de los datos de entrada procesados (reportes, características combinadas):", X_procesado.shape)
print("Ejemplo de un reporte procesado (fila 0):\n", X_procesado[0])
print("\nForma de las prioridades codificadas (reportes, categorías):", y_prioridades.shape)
print("Ejemplo de una prioridad codificada (Alta -> [0,0,1]):\n", y_prioridades[0])


# --- 4. Construir la Red Neuronal ---
# Usaremos un modelo secuencial, que es una pila lineal de capas.
modelo = Sequential()

# Capa de Entrada: Le decimos cuántas "columnas" de datos tiene nuestra entrada.
modelo.add(Input(shape=(X_procesado.shape[1],)))

# Primera Capa Oculta: 16 neuronas. 'relu' es una función de activación común.
# Esta capa empieza a encontrar patrones en los datos combinados.
modelo.add(Dense(16, activation='relu'))

# Segunda Capa Oculta: 8 neuronas, para refinar los patrones.
modelo.add(Dense(8, activation='relu'))

# Capa de Salida: 3 neuronas, una para cada categoría de prioridad (Baja, Media, Alta).
# 'softmax' asegura que las salidas sumen 1, dándonos una distribución de probabilidad.
modelo.add(Dense(3, activation='softmax'))

# Compilar el modelo: Prepara el modelo para el entrenamiento.
# 'adam' es un optimizador eficiente.
# 'categorical_crossentropy' es la función de pérdida adecuada para clasificación multiclase.
modelo.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("\n--- Arquitectura del Modelo ---")
modelo.summary()


# --- 5. Entrenar la Red Neuronal ---
print("\n--- Iniciando Entrenamiento ---")
# Entrenamos el modelo con nuestros datos procesados.
# epochs: cuántas veces el modelo verá el conjunto de datos completo.
# batch_size: cuántos reportes procesa antes de actualizar sus pesos.
# Con pocos datos, la precisión puede variar mucho. En un caso real, necesitaríamos miles de ejemplos.
modelo.fit(X_procesado, y_prioridades, epochs=60, batch_size=1, verbose=1)


# --- 6. Usar el Modelo Entrenado para Predecir un Nuevo Reporte ---
print("\n--- Realizando una Predicción ---")

# Nuevo reporte que el modelo nunca ha visto.
nuevo_incidente = {
    'reporte_texto': ["Hay un cable electrico cortado en el suelo cerca de una escuela"],
    'categoria': ['Alumbrado'],
    'ubicacion': ['Zona Residencial'],
    'hora': [14],
    'dia': ['Dia de semana']
}
nuevo_df = pd.DataFrame(nuevo_incidente)

print("Nuevo Incidente:", nuevo_incidente)

# Preprocesamos el nuevo reporte EXACTAMENTE igual que los datos de entrenamiento.
nuevo_incidente_procesado = preprocessor.transform(nuevo_df).toarray()

# Realizamos la predicción.
prediccion = modelo.predict(nuevo_incidente_procesado)
prioridad_predicha_idx = np.argmax(prediccion, axis=1)

# Mapear el resultado numérico a una etiqueta legible.
mapa_prioridades = {0: "Baja", 1: "Media", 2: "Alta"}
# Usamos el encoder de prioridades para obtener las categorías en el orden correcto
categorias_prioridad = [mapa_prioridades[i] for i in range(len(priority_encoder.categories_[0]))]


print("\n--- Resultado ---")
print("Probabilidades por categoría (Baja, Media, Alta):", prediccion)
print(f"Predicción final: Prioridad **{mapa_prioridades[prioridad_predicha_idx[0]]}**")