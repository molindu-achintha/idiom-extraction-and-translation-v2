import os
import json
import shutil
from datetime import datetime
from config.settings import MODEL_SAVE_DIR

class ModelPromoter:
    # handles model promotion based on performance metrics
    
    def __init__(self):
        self.promotion_history = []
        self.current_model_version = "v1.0.0"
        self.staging_dir = os.path.join(MODEL_SAVE_DIR, "staging")
        self.production_dir = os.path.join(MODEL_SAVE_DIR, "production")
        self.history_file = os.path.join(MODEL_SAVE_DIR, "promotion_history.json")
        print("model promoter initialized")
    
    def evaluate_for_promotion(self, model_name, metrics, threshold=0.8):
        # evaluate if a model should be promoted based on metrics
        print(f"evaluating {model_name} for promotion")
        
        accuracy = metrics.get("accuracy", 0)
        confidence = metrics.get("avg_confidence", 0)
        feedback_rating = metrics.get("feedback_rating", 0)
        
        # calculate promotion score
        score = (accuracy * 0.4) + (confidence * 0.3) + (feedback_rating / 5 * 0.3)
        
        should_promote = score >= threshold
        
        result = {
            "model_name": model_name,
            "score": score,
            "should_promote": should_promote,
            "accuracy": accuracy,
            "confidence": confidence,
            "feedback_rating": feedback_rating,
            "threshold": threshold,
            "evaluated_at": datetime.now().isoformat()
        }
        
        print(f"promotion score: {score:.3f}, should promote: {should_promote}")
        return result
    
    def promote_model(self, model_name, source_path, metrics):
        # promote a model from staging to production
        print(f"promoting model: {model_name}")
        
        os.makedirs(self.production_dir, exist_ok=True)
        
        # generate new version
        version_parts = self.current_model_version.replace("v", "").split(".")
        version_parts[2] = str(int(version_parts[2]) + 1)
        new_version = "v" + ".".join(version_parts)
        
        # create promotion record
        promotion = {
            "model_name": model_name,
            "previous_version": self.current_model_version,
            "new_version": new_version,
            "promoted_at": datetime.now().isoformat(),
            "metrics": metrics,
            "source_path": source_path
        }
        
        # copy model to production
        dest_path = os.path.join(self.production_dir, f"{model_name}_{new_version}.json")
        if os.path.exists(source_path):
            shutil.copy2(source_path, dest_path)
            print(f"copied model to {dest_path}")
        
        self.promotion_history.append(promotion)
        self.current_model_version = new_version
        
        print(f"model promoted to version {new_version}")
        return promotion
    
    def rollback(self, model_name, target_version=None):
        # rollback to a previous model version
        print(f"rolling back model: {model_name}")
        
        # find previous version in history
        model_promotions = [p for p in self.promotion_history 
                          if p.get("model_name") == model_name]
        
        if not model_promotions:
            print("no promotion history found for rollback")
            return None
        
        if target_version:
            # rollback to specific version
            target = next((p for p in model_promotions 
                          if p.get("new_version") == target_version), None)
        else:
            # rollback to previous version
            if len(model_promotions) < 2:
                print("not enough history for rollback")
                return None
            target = model_promotions[-2]
        
        if target:
            rollback_record = {
                "model_name": model_name,
                "rolled_back_from": self.current_model_version,
                "rolled_back_to": target.get("new_version"),
                "timestamp": datetime.now().isoformat()
            }
            
            self.current_model_version = target.get("new_version")
            print(f"rolled back to version {self.current_model_version}")
            return rollback_record
        
        print("rollback target not found")
        return None
    
    def get_promotion_history(self, model_name=None):
        # get promotion history optionally filtered by model
        if model_name:
            history = [p for p in self.promotion_history 
                      if p.get("model_name") == model_name]
        else:
            history = self.promotion_history
        
        print(f"returning {len(history)} promotion records")
        return history
    
    def save(self):
        # save promotion history
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        data = {
            "current_version": self.current_model_version,
            "history": self.promotion_history
        }
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("promotion history saved")
    
    def load(self):
        # load promotion history
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.current_model_version = data.get("current_version", "v1.0.0")
            self.promotion_history = data.get("history", [])
            print(f"loaded promotion history, current version: {self.current_model_version}")
        else:
            print("no promotion history found")
