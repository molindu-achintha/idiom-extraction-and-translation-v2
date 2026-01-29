from data.data_loader import data_loader

class IdiomSpaceClassifier:
    # compares detected spans against known idiom space
    
    def __init__(self):
        self.idiom_dictionary = {}
        self.known_idioms = []
        print("idiom space classifier initialized")
    
    def load_idiom_space(self, dictionary=None):
        # load the idiom dictionary/space
        if dictionary:
            self.idiom_dictionary = dictionary
        else:
            self.idiom_dictionary = data_loader.load_idiom_dictionary()
        
        self.known_idioms = list(self.idiom_dictionary.keys())
        print(f"loaded {len(self.known_idioms)} idioms into space")
    
    def classify(self, detected_span):
        # check if a detected span matches a known idiom
        idiom = detected_span.get("idiom", "").lower()
        
        # exact match check
        for known in self.known_idioms:
            if idiom == known.lower():
                print(f"found exact match in idiom space: {known}")
                return {
                    "is_known": True,
                    "matched_idiom": known,
                    "idiom_data": self.idiom_dictionary[known],
                    "match_type": "exact"
                }
        
        # partial match check
        for known in self.known_idioms:
            if idiom in known.lower() or known.lower() in idiom:
                print(f"found partial match in idiom space: {known}")
                return {
                    "is_known": True,
                    "matched_idiom": known,
                    "idiom_data": self.idiom_dictionary[known],
                    "match_type": "partial"
                }
        
        print(f"no match found for: {idiom}")
        return {
            "is_known": False,
            "matched_idiom": None,
            "idiom_data": None,
            "match_type": "none"
        }
    
    def get_idiom_info(self, idiom):
        # get information about a specific idiom
        idiom_lower = idiom.lower()
        for known, data in self.idiom_dictionary.items():
            if idiom_lower == known.lower():
                return data
        return None
