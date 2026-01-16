import numpy as np
import tensorflow as tf
from typing import List, Dict


class ResumeQualityModel:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu', input_shape=[5]),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        self.model = model

    def predict(self, features: List[float]) -> Dict[str, float]:
        features_array = np.array([features], dtype=np.float32)
        prediction = self.model.predict(features_array, verbose=0)[0][0]
        quality = 'ХОРОШЕЕ' if prediction >= 0.5 else "ПЛОХОЕ"

        return {
            'probability': float(prediction),
            'quality': quality,
            'is_good': bool(prediction >= 0.5)
        }

model = ResumeQualityModel()