import json
import os
from datetime import datetime
from config.settings import DATA_DIR

class FeedbackCollector:
    # collects user feedback on idiom translations
    
    def __init__(self):
        self.feedback_store = []
        self.feedback_file = os.path.join(DATA_DIR, "feedback.json")
        os.makedirs(DATA_DIR, exist_ok=True)
        print("feedback collector initialized")
    
    def collect(self, original_text, idiom, predicted_translation, user_rating, 
                corrected_translation=None, comments=None):
        # collect feedback for a translation
        print(f"collecting feedback for idiom: {idiom}")
        
        feedback = {
            "timestamp": datetime.now().isoformat(),
            "original_text": original_text,
            "idiom": idiom,
            "predicted_translation": predicted_translation,
            "user_rating": user_rating,  # 1-5 scale
            "corrected_translation": corrected_translation,
            "comments": comments,
            "is_correct": user_rating >= 4
        }
        
        self.feedback_store.append(feedback)
        print(f"feedback collected, rating: {user_rating}")
        
        return feedback
    
    def get_feedback_stats(self):
        # get statistics about collected feedback
        total = len(self.feedback_store)
        if total == 0:
            return {"total": 0, "average_rating": 0, "accuracy": 0}
        
        ratings = [f.get("user_rating", 0) for f in self.feedback_store]
        correct = sum(1 for f in self.feedback_store if f.get("is_correct", False))
        
        stats = {
            "total": total,
            "average_rating": sum(ratings) / total,
            "accuracy": correct / total,
            "corrected_count": sum(1 for f in self.feedback_store if f.get("corrected_translation"))
        }
        
        print(f"feedback stats: {total} entries, avg rating: {stats['average_rating']:.2f}")
        return stats
    
    def get_corrected_translations(self):
        # get all user-corrected translations for retraining
        corrections = []
        for f in self.feedback_store:
            if f.get("corrected_translation"):
                corrections.append({
                    "idiom": f.get("idiom"),
                    "original": f.get("predicted_translation"),
                    "corrected": f.get("corrected_translation"),
                    "context": f.get("original_text")
                })
        
        print(f"found {len(corrections)} corrected translations")
        return corrections
    
    def save(self):
        # save feedback to file
        with open(self.feedback_file, 'w', encoding='utf-8') as f:
            json.dump(self.feedback_store, f, ensure_ascii=False, indent=2)
        print(f"saved {len(self.feedback_store)} feedback entries")
    
    def load(self):
        # load feedback from file
        if os.path.exists(self.feedback_file):
            with open(self.feedback_file, 'r', encoding='utf-8') as f:
                self.feedback_store = json.load(f)
            print(f"loaded {len(self.feedback_store)} feedback entries")
        else:
            print("no existing feedback file found")
