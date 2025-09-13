from .model import SignLanguageModel

class SignLanguageTranslator:
    def __init__(self):
        self.model = SignLanguageModel()

    def translate_frame(self, frame):
        """Translate a single frame to text"""
        if frame is None:
            return "No input frame"
        
        return self.model.predict(frame)
