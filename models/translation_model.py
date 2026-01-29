import json
import os
from utils.openrouter_client import openrouter
from config.settings import MODEL_SAVE_DIR

class TranslationModel:
    # sequence-to-sequence translation model for idiom translation
    
    def __init__(self, source_lang="en", target_lang="si"):
        self.client = openrouter
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.translation_cache = {}
        self.idiom_translations = {}
        self.is_trained = False
        print(f"translation model initialized ({source_lang} -> {target_lang})")
    
    def train(self, parallel_corpus, idiom_dictionary):
        # train on parallel corpus and idiom dictionary
        print(f"training translation model on {len(parallel_corpus)} pairs")
        
        # store idiom translations from dictionary
        for idiom, data in idiom_dictionary.items():
            translation = data.get("translation", "")
            if translation:
                self.idiom_translations[idiom.lower()] = translation
        
        # learn from parallel corpus
        for pair in parallel_corpus:
            source = pair.get("source", "")
            target = pair.get("target", "")
            if source and target:
                # simple caching of translations
                self.translation_cache[source.lower()] = target
        
        self.is_trained = True
        print(f"loaded {len(self.idiom_translations)} idiom translations")
        print("translation model training complete")
    
    def translate_idiom(self, idiom, context=""):
        # translate an idiom considering context
        print(f"translating idiom: {idiom}")
        
        # check cache first
        idiom_lower = idiom.lower()
        if idiom_lower in self.idiom_translations:
            translation = self.idiom_translations[idiom_lower]
            print(f"found cached translation: {translation}")
            return translation
        
        # use llm for translation
        translation = self.client.translate_idiom(
            idiom, 
            context, 
            self.source_lang, 
            self.target_lang
        )
        
        # cache the translation
        self.idiom_translations[idiom_lower] = translation
        
        return translation
    
    def translate_sentence(self, sentence, idiom_spans=[]):
        # translate a sentence, handling idioms appropriately
        print(f"translating sentence with {len(idiom_spans)} idioms")
        
        # if no idioms, do simple translation
        if not idiom_spans:
            prompt = f"Translate to {self.target_lang}: {sentence}"
            return self.client.generate_text(prompt)
        
        # collect idiom translations
        idiom_translations = {}
        for span in idiom_spans:
            idiom = span.get("idiom", "")
            if idiom:
                idiom_translations[idiom] = self.translate_idiom(idiom, sentence)
        
        # build translation prompt with idiom hints
        prompt = f"""Translate the following text from {self.source_lang} to {self.target_lang}.
The text contains idioms that should be translated as follows:
"""
        for idiom, trans in idiom_translations.items():
            prompt += f"- '{idiom}' should be translated as '{trans}'\n"
        
        prompt += f"\nText: {sentence}\n\nProvide only the translation."
        
        translation = self.client.generate_text(prompt)
        print("sentence translation complete")
        
        return translation.strip()
    
    def save(self, filepath=None):
        # save the trained model
        if not filepath:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            filepath = os.path.join(MODEL_SAVE_DIR, "translation_model.json")
        
        model_data = {
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "idiom_translations": self.idiom_translations,
            "is_trained": self.is_trained
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        print(f"model saved to {filepath}")
    
    def load(self, filepath=None):
        # load a trained model
        if not filepath:
            filepath = os.path.join(MODEL_SAVE_DIR, "translation_model.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            self.source_lang = model_data.get("source_lang", "en")
            self.target_lang = model_data.get("target_lang", "si")
            self.idiom_translations = model_data.get("idiom_translations", {})
            self.is_trained = model_data.get("is_trained", False)
            print(f"model loaded from {filepath}")
        else:
            print(f"no saved model found at {filepath}")
