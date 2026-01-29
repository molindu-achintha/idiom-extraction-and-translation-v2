import os
import json
import csv
from config.settings import DATA_DIR

class DataLoader:
    # handles loading of various data sources for the idiom pipeline
    
    def __init__(self):
        self.data_dir = DATA_DIR
        print(f"data loader initialized with directory: {self.data_dir}")
    
    def load_parallel_corpus(self, filepath=None):
        # load parallel corpus containing source and target language pairs
        print("loading parallel corpus")
        
        if filepath and os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                if filepath.endswith('.json'):
                    data = json.load(f)
                elif filepath.endswith('.csv'):
                    reader = csv.DictReader(f)
                    data = list(reader)
                else:
                    # assume tsv format with source\ttarget
                    data = []
                    for line in f:
                        parts = line.strip().split('\t')
                        if len(parts) >= 2:
                            data.append({"source": parts[0], "target": parts[1]})
            print(f"loaded {len(data)} parallel sentence pairs")
            return data
        
        # return sample data for testing
        sample_data = [
            {"source": "It's raining cats and dogs outside.", "target": "එළියේ හොඳටම වැස්ස වහිනවා."},
            {"source": "He kicked the bucket last night.", "target": "ඔහු ඊයේ රාත්‍රියේ මිය ගියා."},
            {"source": "She let the cat out of the bag.", "target": "ඇය රහස හෙළි කළා."},
            {"source": "Break a leg at your performance!", "target": "ඔබේ ප්‍රදර්ශනයට සුබ පැතුම්!"},
            {"source": "That test was a piece of cake.", "target": "ඒ පරීක්ෂණය ඉතා පහසු විය."}
        ]
        print(f"loaded {len(sample_data)} sample parallel pairs")
        return sample_data
    
    def load_idiom_dictionary(self, filepath=None):
        # load idiom dictionary with definitions and translations
        print("loading idiom dictionary")
        
        if filepath and os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"loaded {len(data)} idiom entries")
            return data
        
        # return sample idiom dictionary
        sample_dict = {
            "raining cats and dogs": {
                "meaning": "raining very heavily",
                "translation": "හොඳටම වැස්ස වහිනවා",
                "type": "weather",
                "literal": False
            },
            "kick the bucket": {
                "meaning": "to die",
                "translation": "මිය යනවා",
                "type": "death",
                "literal": False
            },
            "let the cat out of the bag": {
                "meaning": "reveal a secret",
                "translation": "රහස හෙළි කරනවා",
                "type": "secrets",
                "literal": False
            },
            "break a leg": {
                "meaning": "good luck",
                "translation": "සුබ පැතුම්",
                "type": "wishes",
                "literal": False
            },
            "piece of cake": {
                "meaning": "something very easy",
                "translation": "ඉතා පහසු",
                "type": "difficulty",
                "literal": False
            },
            "cost an arm and a leg": {
                "meaning": "very expensive",
                "translation": "ඉතා මිල අධික",
                "type": "money",
                "literal": False
            },
            "hit the nail on the head": {
                "meaning": "to be exactly right",
                "translation": "හරියටම කියනවා",
                "type": "accuracy",
                "literal": False
            },
            "spill the beans": {
                "meaning": "reveal secret information",
                "translation": "රහස් හෙළි කරනවා",
                "type": "secrets",
                "literal": False
            }
        }
        print(f"loaded {len(sample_dict)} sample idiom entries")
        return sample_dict
    
    def load_annotated_corpus(self, filepath=None):
        # load annotated idiom corpus with labeled examples
        print("loading annotated idiom corpus")
        
        if filepath and os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"loaded {len(data)} annotated examples")
            return data
        
        # return sample annotated data
        sample_corpus = [
            {
                "text": "It's raining cats and dogs outside.",
                "idiom": "raining cats and dogs",
                "start": 5,
                "end": 26,
                "context": "weather description",
                "idiom_type": "weather",
                "usage": "figurative"
            },
            {
                "text": "The old man kicked the bucket yesterday.",
                "idiom": "kicked the bucket",
                "start": 12,
                "end": 29,
                "context": "death announcement",
                "idiom_type": "death",
                "usage": "figurative"
            },
            {
                "text": "She accidentally let the cat out of the bag about the surprise party.",
                "idiom": "let the cat out of the bag",
                "start": 17,
                "end": 43,
                "context": "revealing secrets",
                "idiom_type": "secrets",
                "usage": "figurative"
            },
            {
                "text": "Break a leg at the audition tomorrow!",
                "idiom": "Break a leg",
                "start": 0,
                "end": 11,
                "context": "wishing luck",
                "idiom_type": "wishes",
                "usage": "figurative"
            },
            {
                "text": "The math exam was a piece of cake for the top students.",
                "idiom": "piece of cake",
                "start": 22,
                "end": 35,
                "context": "describing difficulty",
                "idiom_type": "difficulty",
                "usage": "figurative"
            }
        ]
        print(f"loaded {len(sample_corpus)} sample annotated examples")
        return sample_corpus
    
    def load_all_data(self):
        # load all data sources and return as a dictionary
        print("loading all data sources")
        
        data = {
            "parallel_corpus": self.load_parallel_corpus(),
            "idiom_dictionary": self.load_idiom_dictionary(),
            "annotated_corpus": self.load_annotated_corpus()
        }
        
        print("all data sources loaded successfully")
        return data


# create a global instance for easy access
data_loader = DataLoader()
