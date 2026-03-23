import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

print(" INICIANDO MODELO DEEP LEARNING (AUTOENCODER)")

# =========================
# 1. DATOS
# =========================
X_train = np.array([
    [25, 60, 0.1],
    [30, 70, 0.2],
    [28, 65, 0.15],
    [27, 62, 0.12]
])

#  NORMALIZACIÓN (CLAVE)
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train_norm = (X_train - mean) / std

# =========================
# 2. MODELO
# =========================
input_layer = keras.Input(shape=(3,))
encoded = layers.Dense(8, activation='relu')(input_layer)
encoded = layers.Dense(4, activation='relu')(encoded)

decoded = layers.Dense(8, activation='relu')(encoded)
decoded = layers.Dense(3, activation='linear')(decoded)

autoencoder = keras.Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

print(" Entrenando...")

# =========================
# 3. ENTRENAMIENTO
# =========================
history = autoencoder.fit(
    X_train_norm, X_train_norm,
    epochs=50,
    verbose=0
)

print(" Entrenamiento terminado")

# =========================
# 4. GRÁFICA
# =========================
plt.figure()
plt.plot(history.history['loss'])
plt.title('Entrenamiento')
plt.savefig("grafica.png")

print(" Gráfica guardada")

# =========================
# 5. PRUEBA
# =========================
test_data = np.array([
    [26, 63, 0.11],  # normal
    [29, 66, 0.14],  # normal
    [80, 10, 5]      # anomalía
])

#  NORMALIZAR TEST
test_norm = (test_data - mean) / std

# Predicción
recon = autoencoder.predict(test_norm)

# Error
error = np.mean((test_norm - recon)**2, axis=1)

print("\n Errores:")
for i, e in enumerate(error):
    print(f"Dato {i}: {e:.6f}")

# =========================
# 6. DETECCIÓN
# =========================
threshold = 0.5  # ajustado

print("\n Clasificación:")
for i, e in enumerate(error):
    if e > threshold:
        print(f"Dato {i}: ANOMALÍA")
    else:
        print(f"Dato {i}: NORMAL")

print("\n PROGRAMA TERMINADO")
input("Presiona ENTER...")
