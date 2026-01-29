import re
from config.settings import MAX_SEQUENCE_LENGTH

class Preprocessor:
    # text preprocessing and data aggregation for the idiom pipeline
    
    def __init__(self):
        self.max_length = MAX_SEQUENCE_LENGTH
        print("preprocessor initialized")
    
    def clean_text(self, text):
        # clean and normalize text
        if not text:
            return ""
        
        # remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize(self, text):
        # simple word tokenization
        text = self.clean_text(text)
        tokens = text.split()
        print(f"tokenized text into {len(tokens)} tokens")
        return tokens
    
    def preprocess_sentence(self, sentence):
        # preprocess a single sentence for model input
        sentence = self.clean_text(sentence)
        
        # truncate if too long
        tokens = sentence.split()
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
            sentence = ' '.join(tokens)
            print(f"truncated sentence to {self.max_length} tokens")
        
        return sentence
    
    def preprocess_batch(self, sentences):
        # preprocess a batch of sentences
        print(f"preprocessing batch of {len(sentences)} sentences")
        processed = [self.preprocess_sentence(s) for s in sentences]
        return processed
    
    def extract_context_window(self, text, start_idx, end_idx, window_size=50):
        # extract context around an idiom span
        left_start = max(0, start_idx - window_size)
        right_end = min(len(text), end_idx + window_size)
        
        context = text[left_start:right_end]
        print(f"extracted context window of {len(context)} characters")
        return context
    
    def prepare_training_data(self, annotated_corpus):
        # prepare training data from annotated corpus
        print(f"preparing training data from {len(annotated_corpus)} examples")
        
        prepared_data = []
        for item in annotated_corpus:
            text = self.preprocess_sentence(item.get("text", ""))
            idiom = item.get("idiom", "")
            context = item.get("context", "")
            idiom_type = item.get("idiom_type", "unknown")
            usage = item.get("usage", "figurative")
            
            prepared_data.append({
                "text": text,
                "idiom": idiom,
                "context": context,
                "idiom_type": idiom_type,
                "usage": usage,
                "start": item.get("start", 0),
                "end": item.get("end", len(idiom))
            })
        
        print(f"prepared {len(prepared_data)} training examples")
        return prepared_data
    
    def aggregate_data(self, parallel_corpus, idiom_dictionary, annotated_corpus):
        # aggregate data from all sources
        print("aggregating data from all sources")
        
        aggregated = {
            "training_examples": self.prepare_training_data(annotated_corpus),
            "idiom_lookup": idiom_dictionary,
            "translation_pairs": parallel_corpus,
            "idiom_list": list(idiom_dictionary.keys())
        }
        
        print(f"aggregated data ready")
        print(f"  training examples: {len(aggregated['training_examples'])}")
        print(f"  idiom lookup entries: {len(aggregated['idiom_lookup'])}")
        print(f"  translation pairs: {len(aggregated['translation_pairs'])}")
        
        return aggregated


# create a global instance for easy access
preprocessor = Preprocessor()
