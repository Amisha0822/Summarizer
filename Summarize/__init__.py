import logging
import os
import json
import tempfile
import time
import azure.functions as func
from azure.storage.blob import BlobServiceClient
import torch
from transformers import BartForConditionalGeneration, BartTokenizer

# --- Global Cache ---
_MODEL_CACHE = None
_TOKENIZER_CACHE = None
_MODEL_PATH = os.path.join(tempfile.gettempdir(), "model")

def load_model_from_blob():
    """Downloads model artifacts from Azure Blob Storage if not present locally."""
    # Check if model dir exists and is not empty
    if os.path.exists(_MODEL_PATH) and os.listdir(_MODEL_PATH):
        logging.info(f"Model files found in {_MODEL_PATH}. Skipping download.")
        return

    logging.info(f"Downloading model files to {_MODEL_PATH}...")
    os.makedirs(_MODEL_PATH, exist_ok=True)
    
    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not conn_str:
        raise ValueError("AZURE_STORAGE_CONNECTION_STRING is not set.")

    blob_service_client = BlobServiceClient.from_connection_string(conn_str)
    container_client = blob_service_client.get_container_client("model")
    
    downloaded_files = []
    for blob in container_client.list_blobs():
        blob_client = container_client.get_blob_client(blob)
        download_path = os.path.join(_MODEL_PATH, blob.name)
        
        # Ensure subdirectory exists if blob is in a folder
        os.makedirs(os.path.dirname(download_path), exist_ok=True)
        
        with open(download_path, "wb") as download_file:
            download_file.write(blob_client.download_blob().readall())
        downloaded_files.append(blob.name)
        
    logging.info(f"Downloaded {len(downloaded_files)} files: {downloaded_files}")

def get_model_and_tokenizer():
    """Returns cached model and tokenizer, loading them if necessary."""
    global _MODEL_CACHE, _TOKENIZER_CACHE
    
    if _MODEL_CACHE is not None and _TOKENIZER_CACHE is not None:
        return _MODEL_CACHE, _TOKENIZER_CACHE
        
    logging.info("Initializing model and tokenizer...")
    start_time = time.time()
    
    # 1. Ensure files exist
    load_model_from_blob()
    
    # 2. Load Tokenizer
    _TOKENIZER_CACHE = BartTokenizer.from_pretrained(_MODEL_PATH)
    
    # 3. Load Model
    _MODEL_CACHE = BartForConditionalGeneration.from_pretrained(_MODEL_PATH)
    
    # Optimization: quantized dynamic if CPU only (optional, good for Flex Consumption)
    # _MODEL_CACHE = torch.quantization.quantize_dynamic(
    #     _MODEL_CACHE, {torch.nn.Linear}, dtype=torch.qint8
    # )
    
    _MODEL_CACHE.eval() # Set to eval mode
    
    logging.info(f"Model loaded in {time.time() - start_time:.2f} seconds.")
    return _MODEL_CACHE, _TOKENIZER_CACHE

def main(req: func.HttpRequest) -> func.HttpResponse:
    logging.info('Python HTTP trigger function processed a request.')

    try:
        # --- 1. Validation ---
        try:
            req_body = req.get_json()
        except ValueError:
            return func.HttpResponse(
                json.dumps({"error": "Invalid JSON"}), 
                status_code=400, 
                mimetype="application/json"
            )
        
        text = req_body.get('text')
        
        if not text:
            return func.HttpResponse(
                json.dumps({"error": "Field 'text' is required and must not be empty."}),
                status_code=400,
                mimetype="application/json"
            )
            
        word_count = len(text.split())
        if word_count > 600:
             return func.HttpResponse(
                json.dumps({"error": f"Input too long. Max 600 words. Recieved approx {word_count}."}),
                status_code=400,
                mimetype="application/json"
            )

        # --- 2. Inference ---
        model, tokenizer = get_model_and_tokenizer()
        
        with torch.no_grad():
            inputs = tokenizer(
                text, 
                max_length=1024, 
                truncation=True, 
                return_tensors="pt"
            )
            
            summary_ids = model.generate(
                inputs["input_ids"], 
                num_beams=4, 
                max_length=150, 
                min_length=40, 
                length_penalty=2.0, 
                early_stopping=True
            )
            
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        return func.HttpResponse(
            json.dumps({"summary": summary}),
            status_code=200,
            mimetype="application/json"
        )

    except Exception as e:
        logging.error(f"Error occurred: {str(e)}", exc_info=True)
        return func.HttpResponse(
            json.dumps({"error": "Internal Server Error", "details": str(e)}),
            status_code=500,
            mimetype="application/json"
        )
