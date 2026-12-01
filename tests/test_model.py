"""Tests for :class:`emotion_voice_app.model.EmotionRecognizer` (no TensorFlow)."""

from emotion_voice_app.model import EmotionRecognizer


class FakeArray:
    def __init__(self, values):
        self.values = values

    def argmax(self):
        return max(range(len(self.values)), key=self.values.__getitem__)

    def max(self):
        return max(self.values)


class FakeModel:
    def __init__(self, values):
        self.values = values
        self.seen = None

    def predict(self, features):
        self.seen = features
        return FakeArray(self.values)


def test_predict_emotion_returns_index_and_confidence():
    model = FakeModel([0.1, 0.7, 0.2])
    recognizer = EmotionRecognizer(model=model, feature_extractor=lambda path: "features")
    index, confidence = recognizer.predict_emotion("clip.wav")
    assert index == 1
    assert round(confidence, 2) == 0.7
    assert model.seen == "features"


def test_extract_features_uses_injected_extractor():
    recognizer = EmotionRecognizer(model=FakeModel([1.0]), feature_extractor=lambda path: path.upper())
    assert recognizer.extract_features("clip.wav") == "CLIP.WAV"


def test_model_and_extractor_are_lazy():
    recognizer = EmotionRecognizer()
    assert recognizer._model is None
    assert recognizer._feature_extractor is None
