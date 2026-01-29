import json
import os
from utils.openrouter_client import openrouter
from config.settings import MODEL_SAVE_DIR

class IdiomTypeClassifier:
    # classifies the type/category of detected idioms
    
    def __init__(self):
        self.client = openrouter
        self.idiom_types = [
            "weather",
            "death",
            "money",
            "time",
            "emotions",
            "relationships",
            "success",
            "failure",
            "difficulty",
            "secrets",
            "wishes",
            "accuracy",
            "general"
        ]
        self.type_examples = {}
        self.is_trained = False
        print("idiom type classifier initialized")
    
    def train(self, training_data, idiom_dictionary):
        # train the classifier on annotated examples and dictionary
        print(f"training type classifier on {len(training_data)} examples")
        
        # extract type examples from dictionary
        for idiom, data in idiom_dictionary.items():
            idiom_type = data.get("type", "general")
            if idiom_type not in self.type_examples:
                self.type_examples[idiom_type] = []
            self.type_examples[idiom_type].append(idiom)
        
        # add examples from training data
        for example in training_data:
            idiom = example.get("idiom", "")
            idiom_type = example.get("idiom_type", "general")
            if idiom_type not in self.type_examples:
                self.type_examples[idiom_type] = []
            if idiom and idiom not in self.type_examples[idiom_type]:
                self.type_examples[idiom_type].append(idiom)
        
        self.is_trained = True
        print(f"trained with {len(self.type_examples)} idiom types")
    
    def classify(self, idiom, context=""):
        # classify the type of an idiom
        print(f"classifying type for idiom: {idiom}")
        
        # first check if idiom exists in our examples
        for idiom_type, examples in self.type_examples.items():
            for example in examples:
                if idiom.lower() == example.lower():
                    print(f"found exact match, type: {idiom_type}")
                    return idiom_type
        
        # use llm for classification
        prompt = f"""Classify this idiom into one of the following categories:
{', '.join(self.idiom_types)}

Idiom: {idiom}
Context: {context if context else 'not provided'}

Return only the category name."""
        
        result = self.client.generate_text(prompt)
        result = result.strip().lower()
        
        # find matching type
        for idiom_type in self.idiom_types:
            if idiom_type.lower() in result:
                print(f"classified as: {idiom_type}")
                return idiom_type
        
        print("classified as: general (default)")
        return "general"
    
    def save(self, filepath=None):
        # save the trained model
        if not filepath:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            filepath = os.path.join(MODEL_SAVE_DIR, "type_classifier.json")
        
        model_data = {
            "idiom_types": self.idiom_types,
            "type_examples": self.type_examples,
            "is_trained": self.is_trained
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        print(f"model saved to {filepath}")
    
    def load(self, filepath=None):
        # load a trained model
        if not filepath:
            filepath = os.path.join(MODEL_SAVE_DIR, "type_classifier.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            self.idiom_types = model_data.get("idiom_types", self.idiom_types)
            self.type_examples = model_data.get("type_examples", {})
            self.is_trained = model_data.get("is_trained", False)
            print(f"model loaded from {filepath}")
        else:
            print(f"no saved model found at {filepath}")
