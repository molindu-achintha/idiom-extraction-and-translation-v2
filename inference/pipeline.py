from models.idiom_span_detector import IdiomSpanDetector
from models.usage_context_classifier import UsageContextClassifier
from models.idiom_type_classifier import IdiomTypeClassifier
from models.translation_model import TranslationModel
from inference.idiom_space_classifier import IdiomSpaceClassifier
from data.preprocessor import preprocessor

class InferencePipeline:
    # online inference pipeline for idiom extraction and translation
    
    def __init__(self):
        self.span_detector = IdiomSpanDetector()
        self.space_classifier = IdiomSpaceClassifier()
        self.context_classifier = UsageContextClassifier()
        self.type_classifier = IdiomTypeClassifier()
        self.translation_model = TranslationModel()
        self.is_initialized = False
        print("inference pipeline initialized")
    
    def initialize(self, models=None, idiom_dictionary=None):
        # initialize the pipeline with trained models
        print("initializing inference pipeline")
        
        if models:
            # use provided models
            self.span_detector = models.get("span_detector", self.span_detector)
            self.context_classifier = models.get("context_classifier", self.context_classifier)
            self.type_classifier = models.get("type_classifier", self.type_classifier)
            self.translation_model = models.get("translation_model", self.translation_model)
        else:
            # try to load saved models
            self.span_detector.load()
            self.context_classifier.load()
            self.type_classifier.load()
            self.translation_model.load()
        
        # load idiom space
        self.space_classifier.load_idiom_space(idiom_dictionary)
        
        self.is_initialized = True
        print("inference pipeline ready")
    
    def process(self, text):
        # process input text through the full pipeline
        print(f"processing text: {text[:50]}...")
        
        # preprocess the input
        text = preprocessor.preprocess_sentence(text)
        
        # detect idiom spans
        detected_spans = self.span_detector.detect(text)
        
        if not detected_spans:
            print("no idioms detected in text")
            return {
                "original_text": text,
                "idioms_found": [],
                "translation": self.translation_model.translate_sentence(text, [])
            }
        
        # process each detected span
        results = []
        for span in detected_spans:
            idiom = span.get("idiom", "")
            
            # check against known idiom space
            space_result = self.space_classifier.classify(span)
            
            # classify usage context
            context_result = self.context_classifier.classify(text, idiom)
            
            # classify idiom type
            idiom_type = self.type_classifier.classify(idiom, text)
            
            # get translation for the idiom
            translation = self.translation_model.translate_idiom(idiom, text)
            
            results.append({
                "idiom": idiom,
                "position": {"start": span.get("start"), "end": span.get("end")},
                "confidence": span.get("confidence", 0),
                "is_known": space_result.get("is_known", False),
                "idiom_type": idiom_type,
                "usage_context": context_result.get("usage", "unknown"),
                "context_description": context_result.get("context_description", ""),
                "translation": translation
            })
        
        # get full sentence translation
        full_translation = self.translation_model.translate_sentence(text, detected_spans)
        
        print(f"processed {len(results)} idioms")
        
        return {
            "original_text": text,
            "idioms_found": results,
            "translation": full_translation
        }
    
    def batch_process(self, texts):
        # process multiple texts
        print(f"batch processing {len(texts)} texts")
        
        results = []
        for text in texts:
            result = self.process(text)
            results.append(result)
        
        print(f"batch processing complete")
        return results
    
    def get_idiom_translation(self, idiom, context=""):
        # quick method to just translate an idiom
        return self.translation_model.translate_idiom(idiom, context)
