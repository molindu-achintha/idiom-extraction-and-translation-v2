from data.data_loader import data_loader
from data.preprocessor import preprocessor
from models.idiom_span_detector import IdiomSpanDetector
from models.usage_context_classifier import UsageContextClassifier
from models.idiom_type_classifier import IdiomTypeClassifier
from models.translation_model import TranslationModel

class TrainingOrchestrator:
    # orchestrates the training of all models in the pipeline
    
    def __init__(self):
        self.span_detector = IdiomSpanDetector()
        self.context_classifier = UsageContextClassifier()
        self.type_classifier = IdiomTypeClassifier()
        self.translation_model = TranslationModel()
        self.data = None
        self.aggregated_data = None
        print("training orchestrator initialized")
    
    def load_data(self, parallel_path=None, dictionary_path=None, corpus_path=None):
        # load all training data
        print("loading training data")
        
        parallel = data_loader.load_parallel_corpus(parallel_path)
        dictionary = data_loader.load_idiom_dictionary(dictionary_path)
        corpus = data_loader.load_annotated_corpus(corpus_path)
        
        self.data = {
            "parallel_corpus": parallel,
            "idiom_dictionary": dictionary,
            "annotated_corpus": corpus
        }
        
        # aggregate and preprocess
        self.aggregated_data = preprocessor.aggregate_data(
            parallel, dictionary, corpus
        )
        
        print("training data loaded and aggregated")
        return self.aggregated_data
    
    def train_span_detector(self):
        # train the idiom span detection model
        print("training idiom span detector")
        
        if not self.aggregated_data:
            print("no data loaded, loading now")
            self.load_data()
        
        self.span_detector.train(
            self.aggregated_data["training_examples"],
            self.data["idiom_dictionary"]
        )
        
        print("span detector training complete")
    
    def train_context_classifier(self):
        # train the usage context classifier
        print("training usage context classifier")
        
        if not self.aggregated_data:
            self.load_data()
        
        self.context_classifier.train(
            self.aggregated_data["training_examples"]
        )
        
        print("context classifier training complete")
    
    def train_type_classifier(self):
        # train the idiom type classifier
        print("training idiom type classifier")
        
        if not self.aggregated_data:
            self.load_data()
        
        self.type_classifier.train(
            self.aggregated_data["training_examples"],
            self.data["idiom_dictionary"]
        )
        
        print("type classifier training complete")
    
    def train_translation_model(self):
        # train the translation model
        print("training translation model")
        
        if not self.aggregated_data:
            self.load_data()
        
        self.translation_model.train(
            self.data["parallel_corpus"],
            self.data["idiom_dictionary"]
        )
        
        print("translation model training complete")
    
    def train_all(self):
        # train all models in sequence
        print("starting full training pipeline")
        
        # load data if not already loaded
        if not self.data:
            self.load_data()
        
        # train each model
        self.train_span_detector()
        self.train_context_classifier()
        self.train_type_classifier()
        self.train_translation_model()
        
        print("all models trained successfully")
    
    def save_all_models(self):
        # save all trained models
        print("saving all models")
        
        self.span_detector.save()
        self.context_classifier.save()
        self.type_classifier.save()
        self.translation_model.save()
        
        print("all models saved")
    
    def load_all_models(self):
        # load all pre-trained models
        print("loading all models")
        
        self.span_detector.load()
        self.context_classifier.load()
        self.type_classifier.load()
        self.translation_model.load()
        
        print("all models loaded")
    
    def get_trained_models(self):
        # return all trained model instances
        return {
            "span_detector": self.span_detector,
            "context_classifier": self.context_classifier,
            "type_classifier": self.type_classifier,
            "translation_model": self.translation_model
        }
