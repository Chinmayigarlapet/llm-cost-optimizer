import time
from datetime import datetime
import csv
from groq import Groq
from dotenv import load_dotenv
import os

import tiktoken

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "logs.csv")

FAST_MODEL = "llama-3.1-8b-instant"
POWERFUL_MODEL = "llama-3.3-70b-versatile"

def ask_llm(query, model="llama-3.3-70b-versatile"):
    start = time.time()
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": query}]
    )
    
    end = time.time()
    
    reply = response.choices[0].message.content
    
    return {
        "reply": reply,
        "time": round(end - start, 2)
    }


def choose_model(query):
    if len(query.split()) < 5:
        return FAST_MODEL
    else:
        return POWERFUL_MODEL
    
import os

def log_data(query, model, response_time, total_tokens, total_cost):
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        # Write header ONLY if file is empty
        if file.tell() == 0:
            writer.writerow([
                "query", "model", "time", "tokens", "cost", "timestamp"
            ])

        # ALWAYS write data
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        writer.writerow([
            query, model, response_time, total_tokens, total_cost, timestamp
        ])

def count_tokens(text):
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = len(encoding.encode(text))
    return tokens

def cost_per_token_for_models(model):
    if model == FAST_MODEL:
        return 0.0001
    elif model == POWERFUL_MODEL:
        return 0.0005
    else:
        return 0.0001

if __name__ == "__main__":
    while True:
        q = input("\nYou: ")
        
        model_name = choose_model(q)
        
        print(f"🤖 Using model: {model_name}")
        
        result = ask_llm(q, model=model_name)
        
        print(f"LLM: {result['reply']} (took {result['time']} seconds)")
        input_tokens = count_tokens(q)
        output_tokens = count_tokens(result["reply"])

        total_tokens = input_tokens + output_tokens

        total_cost = total_tokens * cost_per_token_for_models(model_name)

        log_data(q, model_name, result["time"], total_tokens, total_cost)