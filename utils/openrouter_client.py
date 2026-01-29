import requests
import json
from config.settings import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, CHAT_MODEL

class OpenRouterClient:
    # client for interacting with openrouter api for bert and llm access
    
    def __init__(self):
        self.api_key = OPENROUTER_API_KEY
        self.base_url = OPENROUTER_BASE_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Idiom Extraction Pipeline"
        }
        print("openrouter client initialized")
    
    def get_embeddings(self, texts):
        # get bert embeddings for a list of texts
        # openrouter provides embedding endpoints for bert models
        print(f"getting embeddings for {len(texts)} texts")
        
        # for bert embeddings we use the embeddings endpoint
        url = f"{self.base_url}/embeddings"
        
        payload = {
            "model": "text-embedding-ada-002",
            "input": texts
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            result = response.json()
            embeddings = [item["embedding"] for item in result["data"]]
            print(f"received {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            print(f"error getting embeddings: {e}")
            # return mock embeddings for testing when api is not available
            return [[0.0] * 768 for _ in texts]
    
    def generate_text(self, prompt, system_prompt=None):
        # generate text using the chat completion endpoint
        print("generating text via openrouter")
        
        url = f"{self.base_url}/chat/completions"
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": CHAT_MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            result = response.json()
            generated = result["choices"][0]["message"]["content"]
            print("text generation complete")
            return generated
        except Exception as e:
            print(f"error generating text: {e}")
            return ""
    
    def classify_text(self, text, labels):
        # classify text into one of the provided labels
        print(f"classifying text into {len(labels)} categories")
        
        prompt = f"""Classify the following text into one of these categories: {', '.join(labels)}

Text: {text}

Return only the category name, nothing else."""
        
        result = self.generate_text(prompt)
        # find the matching label
        result_lower = result.lower().strip()
        for label in labels:
            if label.lower() in result_lower:
                print(f"classification result: {label}")
                return label
        print(f"classification result: {labels[0]} (default)")
        return labels[0]
    
    def detect_idiom_spans(self, text):
        # detect potential idiom spans in text using llm
        print("detecting idiom spans in text")
        
        prompt = f"""Identify any idiomatic expressions in the following text. 
Return a JSON list of objects with 'idiom' and 'start_index' and 'end_index' fields.
If no idioms are found, return an empty list [].

Text: {text}

Return only valid JSON, nothing else."""
        
        result = self.generate_text(prompt)
        
        try:
            # clean the response and parse json
            result = result.strip()
            if result.startswith("```"):
                result = result.split("```")[1]
                if result.startswith("json"):
                    result = result[4:]
            spans = json.loads(result)
            print(f"found {len(spans)} idiom spans")
            return spans
        except:
            print("no valid json returned, returning empty list")
            return []
    
    def translate_idiom(self, idiom, context, source_lang="en", target_lang="si"):
        # translate an idiom considering its context
        print(f"translating idiom from {source_lang} to {target_lang}")
        
        prompt = f"""Translate the following idiom from {source_lang} to {target_lang}.
Consider the context and provide a culturally appropriate translation.

Idiom: {idiom}
Context: {context}

Provide only the translation, nothing else."""
        
        result = self.generate_text(prompt)
        print(f"translation complete")
        return result.strip()


# create a global instance for easy access
openrouter = OpenRouterClient()
