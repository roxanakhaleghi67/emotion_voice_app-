"""Voice emotion recognition with MFCC features and a Keras model.

Both the Keras model and the feature extractor can be injected and are loaded
lazily, so importing this module (and testing the class) never needs TensorFlow
or librosa.
"""

from __future__ import annotations

DEFAULT_MODEL_PATH = "emotion_model.h5"
N_MFCC = 40


class EmotionRecognizer:
    """Predict the emotion index and confidence of a short voice clip."""

    def __init__(self, model=None, model_path: str = DEFAULT_MODEL_PATH, feature_extractor=None):
        self._model = model
        self.model_path = model_path
        self._feature_extractor = feature_extractor

    def _load_model(self):
        if self._model is None:
            import tensorflow as tf

            self._model = tf.keras.models.load_model(self.model_path)
        return self._model

    def extract_features(self, audio_path):
        """Return a 2-D MFCC feature array for ``audio_path``."""
        if self._feature_extractor is not None:
            return self._feature_extractor(audio_path)

        import librosa
        import numpy as np

        y, sr = librosa.load(audio_path, duration=3, offset=0.5)
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC).T, axis=0)
        return np.expand_dims(mfccs, axis=0)

    def predict_emotion(self, audio_path):
        """Return ``(emotion_index, confidence)``."""
        features = self.extract_features(audio_path)
        prediction = self._load_model().predict(features)
        return int(prediction.argmax()), float(prediction.max())
