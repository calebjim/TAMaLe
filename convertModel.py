import tensorflow as tf
from tensorflow import keras

keras_file = "seismic_model.keras"
tflite_file = "seismic_model.tflite"

# Convert to tensorflow lite
model = keras.models.load_model(keras_file, compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimixations = [
        tf.lite.Optimize.DEFAULT
    ]

tflite_model = converter.convert()

with open(tflite_file, "wb") as file:
    file.write(tflite_model)

print(f"\nConverted {keras_file} to {tflite_file}")
