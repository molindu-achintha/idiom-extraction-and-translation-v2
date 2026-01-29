import json
import os
from datetime import datetime
from collections import defaultdict
from config.settings import DATA_DIR, DRIFT_THRESHOLD

class DriftMonitor:
    # monitors prediction drift and logs performance metrics
    
    def __init__(self):
        self.prediction_log = []
        self.drift_metrics = defaultdict(list)
        self.log_file = os.path.join(DATA_DIR, "drift_log.json")
        os.makedirs(DATA_DIR, exist_ok=True)
        self.baseline_accuracy = 0.8
        print("drift monitor initialized")
    
    def log_prediction(self, input_text, predicted_output, confidence, 
                       actual_output=None, is_correct=None):
        # log a prediction for drift analysis
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "input": input_text[:100],  # truncate for storage
            "predicted": predicted_output,
            "confidence": confidence,
            "actual": actual_output,
            "is_correct": is_correct
        }
        
        self.prediction_log.append(log_entry)
        print(f"logged prediction with confidence: {confidence}")
        
        # check for immediate drift indicators
        if confidence < self.baseline_accuracy - DRIFT_THRESHOLD:
            print("warning: low confidence prediction detected")
    
    def calculate_drift(self, window_size=100):
        # calculate drift metrics over a sliding window
        if len(self.prediction_log) < window_size:
            print(f"not enough data for drift calculation (need {window_size})")
            return None
        
        # get recent predictions
        recent = self.prediction_log[-window_size:]
        
        # calculate metrics
        confidences = [p.get("confidence", 0) for p in recent]
        avg_confidence = sum(confidences) / len(confidences)
        
        correct_count = sum(1 for p in recent if p.get("is_correct", True))
        accuracy = correct_count / len(recent)
        
        # calculate drift from baseline
        confidence_drift = abs(avg_confidence - self.baseline_accuracy)
        accuracy_drift = abs(accuracy - self.baseline_accuracy)
        
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "window_size": window_size,
            "avg_confidence": avg_confidence,
            "accuracy": accuracy,
            "confidence_drift": confidence_drift,
            "accuracy_drift": accuracy_drift,
            "drift_detected": confidence_drift > DRIFT_THRESHOLD or accuracy_drift > DRIFT_THRESHOLD
        }
        
        self.drift_metrics["history"].append(metrics)
        
        print(f"drift calculation: confidence={avg_confidence:.3f}, accuracy={accuracy:.3f}")
        if metrics["drift_detected"]:
            print("warning: drift detected, model retraining may be needed")
        
        return metrics
    
    def check_data_drift(self, new_data_sample, reference_distribution):
        # check for data drift between new samples and reference
        print("checking for data drift")
        
        # simple check based on vocabulary
        new_vocab = set()
        for text in new_data_sample:
            new_vocab.update(text.lower().split())
        
        ref_vocab = set()
        for text in reference_distribution:
            ref_vocab.update(text.lower().split())
        
        # calculate vocabulary overlap
        overlap = len(new_vocab & ref_vocab)
        total = len(new_vocab | ref_vocab)
        similarity = overlap / total if total > 0 else 1.0
        
        drift_detected = similarity < (1 - DRIFT_THRESHOLD)
        
        print(f"vocabulary similarity: {similarity:.3f}")
        if drift_detected:
            print("warning: data drift detected")
        
        return {
            "similarity": similarity,
            "drift_detected": drift_detected,
            "new_terms": len(new_vocab - ref_vocab),
            "missing_terms": len(ref_vocab - new_vocab)
        }
    
    def get_drift_report(self):
        # generate a drift report
        print("generating drift report")
        
        report = {
            "total_predictions": len(self.prediction_log),
            "drift_history": self.drift_metrics.get("history", []),
            "current_status": "stable"
        }
        
        if self.drift_metrics.get("history"):
            latest = self.drift_metrics["history"][-1]
            if latest.get("drift_detected"):
                report["current_status"] = "drift_detected"
        
        print(f"report: {report['total_predictions']} predictions, status: {report['current_status']}")
        return report
    
    def save(self):
        # save logs to file
        data = {
            "prediction_log": self.prediction_log[-1000:],  # keep last 1000
            "drift_metrics": dict(self.drift_metrics)
        }
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("drift logs saved")
    
    def load(self):
        # load logs from file
        if os.path.exists(self.log_file):
            with open(self.log_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.prediction_log = data.get("prediction_log", [])
            self.drift_metrics = defaultdict(list, data.get("drift_metrics", {}))
            print(f"loaded {len(self.prediction_log)} prediction logs")
        else:
            print("no existing drift log found")
