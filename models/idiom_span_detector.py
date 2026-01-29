import json
import os
from utils.openrouter_client import openrouter
from config.settings import MODEL_SAVE_DIR, CONFIDENCE_THRESHOLD

class IdiomSpanDetector:
    # detects idiom spans in text using bert embeddings via openrouter
    
    def __init__(self):
        self.client = openrouter
        self.known_idioms = []
        self.idiom_embeddings = {}
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        self.is_trained = False
        print("idiom span detector initialized")
    
    def train(self, training_data, idiom_dictionary):
        # train the span detector on annotated data
        print(f"training span detector on {len(training_data)} examples")
        
        # store known idioms
        self.known_idioms = list(idiom_dictionary.keys())
        print(f"loaded {len(self.known_idioms)} known idioms")
        
        # get embeddings for each known idiom
        if self.known_idioms:
            print("computing idiom embeddings")
            embeddings = self.client.get_embeddings(self.known_idioms)
            for idiom, emb in zip(self.known_idioms, embeddings):
                self.idiom_embeddings[idiom] = emb
        
        # learn from annotated examples
        for example in training_data:
            idiom = example.get("idiom", "")
            if idiom and idiom not in self.known_idioms:
                self.known_idioms.append(idiom)
        
        self.is_trained = True
        print("span detector training complete")
    
    def detect(self, text):
        # detect idiom spans in the given text
        print(f"detecting idioms in text: {text[:50]}...")
        
        detected_spans = []
        
        # first check for known idioms using string matching
        text_lower = text.lower()
        for idiom in self.known_idioms:
            if idiom.lower() in text_lower:
                start = text_lower.find(idiom.lower())
                end = start + len(idiom)
                detected_spans.append({
                    "idiom": text[start:end],
                    "start": start,
                    "end": end,
                    "confidence": 0.95,
                    "method": "dictionary_match"
                })
                print(f"found known idiom: {idiom}")
        
        # use llm for additional detection
        llm_spans = self.client.detect_idiom_spans(text)
        for span in llm_spans:
            # avoid duplicates
            is_duplicate = False
            for existing in detected_spans:
                if span.get("idiom", "").lower() == existing["idiom"].lower():
                    is_duplicate = True
                    break
            
            if not is_duplicate and span.get("idiom"):
                detected_spans.append({
                    "idiom": span.get("idiom", ""),
                    "start": span.get("start_index", 0),
                    "end": span.get("end_index", 0),
                    "confidence": 0.8,
                    "method": "llm_detection"
                })
        
        print(f"detected {len(detected_spans)} idiom spans")
        return detected_spans
    
    def save(self, filepath=None):
        # save the trained model
        if not filepath:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            filepath = os.path.join(MODEL_SAVE_DIR, "span_detector.json")
        
        model_data = {
            "known_idioms": self.known_idioms,
            "is_trained": self.is_trained
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        print(f"model saved to {filepath}")
    
    def load(self, filepath=None):
        # load a trained model
        if not filepath:
            filepath = os.path.join(MODEL_SAVE_DIR, "span_detector.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            self.known_idioms = model_data.get("known_idioms", [])
            self.is_trained = model_data.get("is_trained", False)
            print(f"model loaded from {filepath}")
        else:
            print(f"no saved model found at {filepath}")
