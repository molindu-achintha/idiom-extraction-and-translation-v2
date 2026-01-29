import os
from dotenv import load_dotenv

# load environment variables
load_dotenv()

# main entry point for the idiom extraction and translation pipeline
print("starting idiom extraction and translation pipeline")

from training.training_orchestrator import TrainingOrchestrator
from inference.pipeline import InferencePipeline
from monitoring.feedback_collector import FeedbackCollector
from monitoring.drift_monitor import DriftMonitor
from monitoring.model_promoter import ModelPromoter

def train_pipeline():
    # train all models in the pipeline
    print("initializing training orchestrator")
    
    orchestrator = TrainingOrchestrator()
    
    # load and prepare data
    print("loading training data")
    orchestrator.load_data()
    
    # train all models
    print("training all models")
    orchestrator.train_all()
    
    # save trained models
    print("saving trained models")
    orchestrator.save_all_models()
    
    print("training complete")
    return orchestrator.get_trained_models()

def run_inference(texts, models=None):
    # run inference on input texts
    print("initializing inference pipeline")
    
    pipeline = InferencePipeline()
    pipeline.initialize(models=models)
    
    # process each text
    results = []
    for text in texts:
        print(f"processing: {text}")
        result = pipeline.process(text)
        results.append(result)
        
        # print results
        print(f"original: {result['original_text']}")
        print(f"translation: {result['translation']}")
        
        if result['idioms_found']:
            print("idioms detected:")
            for idiom_info in result['idioms_found']:
                print(f"  idiom: {idiom_info['idiom']}")
                print(f"  type: {idiom_info['idiom_type']}")
                print(f"  usage: {idiom_info['usage_context']}")
                print(f"  translation: {idiom_info['translation']}")
        else:
            print("no idioms detected")
        print("")
    
    return results

def collect_feedback(idiom, predicted, rating, corrected=None):
    # collect user feedback on a translation
    collector = FeedbackCollector()
    collector.load()
    
    feedback = collector.collect(
        original_text="",
        idiom=idiom,
        predicted_translation=predicted,
        user_rating=rating,
        corrected_translation=corrected
    )
    
    collector.save()
    print(f"feedback collected for: {idiom}")
    return feedback

def check_drift():
    # check for model drift
    monitor = DriftMonitor()
    monitor.load()
    
    report = monitor.get_drift_report()
    print(f"drift status: {report['current_status']}")
    
    return report

def main():
    # main entry point demonstrating the full pipeline
    print("idiom extraction and translation pipeline demo")
    print("")
    
    # check for api key
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        print("warning: OPENROUTER_API_KEY not set")
        print("set it with: export OPENROUTER_API_KEY=your_key")
        print("continuing with sample data only")
    print("")
    
    # train the models
    print("step 1: training models")
    trained_models = train_pipeline()
    print("")
    
    # sample text for inference
    sample_texts = [
        "It's raining cats and dogs outside, we should stay home.",
    ]
    
    # run inference
    print("step 2: running inference")
    results = run_inference(sample_texts, models=trained_models)
    print("")
    
    # demonstrate feedback collection
    print("step 3: simulating feedback collection")
    if results and results[0]['idioms_found']:
        first_idiom = results[0]['idioms_found'][0]
        collect_feedback(
            idiom=first_idiom['idiom'],
            predicted=first_idiom['translation'],
            rating=5
        )
    print("")
    
    # check for drift
    print("step 4: checking for model drift")
    check_drift()
    print("")
    
    print("pipeline demo complete")

if __name__ == "__main__":
    main()
