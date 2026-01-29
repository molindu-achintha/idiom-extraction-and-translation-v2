import os
from dotenv import load_dotenv

# load environment variables from .env file if it exists
load_dotenv()

# openrouter api configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# model configuration for bert via openrouter
BERT_MODEL = "google/bert-base-uncased"  # bert model identifier
CHAT_MODEL = "meta-llama/llama-3.2-3b-instruct:free"  # free model for text generation

# pipeline settings
MAX_SEQUENCE_LENGTH = 512
BATCH_SIZE = 32
CONFIDENCE_THRESHOLD = 0.7

# drift monitoring thresholds
DRIFT_THRESHOLD = 0.1
FEEDBACK_BATCH_SIZE = 100

# file paths for model storage
MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_files")

print("settings loaded successfully")
