import json
import os
from utils.openrouter_client import openrouter
from config.settings import MODEL_SAVE_DIR

class UsageContextClassifier:
    # classifies the usage context of detected idioms
    
    def __init__(self):
        self.client = openrouter
        self.context_types = [
            "figurative",
            "literal", 
            "sarcastic",
            "formal",
            "informal",
            "humorous"
        ]
        self.training_examples = []
        self.is_trained = False
        print("usage context classifier initialized")
    
    def train(self, training_data):
        # train the classifier on annotated examples
        print(f"training context classifier on {len(training_data)} examples")
        
        self.training_examples = []
        for example in training_data:
            self.training_examples.append({
                "text": example.get("text", ""),
                "idiom": example.get("idiom", ""),
                "context": example.get("context", ""),
                "usage": example.get("usage", "figurative")
            })
        
        self.is_trained = True
        print("context classifier training complete")
    
    def classify(self, text, idiom):
        # classify the usage context of an idiom in text
        print(f"classifying usage context for idiom: {idiom}")
        
        prompt = f"""Analyze the usage context of this idiom in the given text.

Text: {text}
Idiom: {idiom}

Classify the usage as one of: {', '.join(self.context_types)}

Also provide a brief description of the context.
Return in JSON format: {{"usage": "...", "context_description": "..."}}"""
        
        result = self.client.generate_text(prompt)
        
        try:
            # parse json response
            result = result.strip()
            if result.startswith("```"):
                result = result.split("```")[1]
                if result.startswith("json"):
                    result = result[4:]
            parsed = json.loads(result)
            usage = parsed.get("usage", "figurative")
            context = parsed.get("context_description", "")
        except:
            # fallback to simple classification
            usage = self.client.classify_text(text, self.context_types)
            context = "general usage"
        
        print(f"classified as: {usage}")
        return {
            "usage": usage,
            "context_description": context
        }
    
    def save(self, filepath=None):
        # save the trained model
        if not filepath:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            filepath = os.path.join(MODEL_SAVE_DIR, "context_classifier.json")
        
        model_data = {
            "context_types": self.context_types,
            "training_examples": self.training_examples,
            "is_trained": self.is_trained
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        print(f"model saved to {filepath}")
    
    def load(self, filepath=None):
        # load a trained model
        if not filepath:
            filepath = os.path.join(MODEL_SAVE_DIR, "context_classifier.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            self.context_types = model_data.get("context_types", self.context_types)
            self.training_examples = model_data.get("training_examples", [])
            self.is_trained = model_data.get("is_trained", False)
            print(f"model loaded from {filepath}")
        else:
            print(f"no saved model found at {filepath}")
