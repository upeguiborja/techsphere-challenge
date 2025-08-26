"""
FastAPI server for biomedical text classification using the trained SVM model.
Accepts title and abstract text and returns predicted clinical categories.
"""

from fastapi import FastAPI, HTTPException, Form, File, UploadFile
from pydantic import BaseModel
from contextlib import asynccontextmanager
import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import json
import os
import polars as pl
import io
from typing import List
import uvicorn

# Global variables for model and tokenizer
model = None
embedding_tokenizer = None
embedding_model = None
device = None
categories = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events"""
    # Startup
    try:
        load_model_and_setup()
        yield
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise
    # Shutdown (if needed)
    # Clean up resources here

# Initialize FastAPI app
app = FastAPI(
    title="Biomedical Text Classifier",
    description="Multi-label classification of biomedical texts into clinical categories",
    version="1.0.0",
    lifespan=lifespan
)

# Pydantic models for request/response
class TextInput(BaseModel):
    title: str
    abstract: str

class PredictionResponse(BaseModel):
    categories: List[str]
    probabilities: dict
    predictions: dict

def load_model_and_setup():
    """Load the trained model and embedding components"""
    global model, embedding_tokenizer, embedding_model, device, categories
    
    # Find the latest model file
    model_files = [f for f in os.listdir("models") if f.endswith(".joblib")]
    if not model_files:
        raise FileNotFoundError("No trained model found in models/ directory")
    
    latest_model = sorted(model_files)[-1]  # Get the latest model
    model_path = f"models/{latest_model}"
    
    # Load the trained SVM model
    model = joblib.load(model_path)
    print(f"✅ Loaded model: {model_path}")
    
    # Load metadata to get categories
    metadata_file = model_path.replace('.joblib', '_metadata.json')
    if os.path.exists(metadata_file):
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
            categories = metadata.get('categories', ['neurological', 'hepatorenal', 'cardiovascular', 'oncological'])
    else:
        categories = ['neurological', 'hepatorenal', 'cardiovascular', 'oncological']
    
    # Setup device for embeddings
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("🚀 Using MPS (GPU) for embeddings")
    else:
        device = torch.device("cpu")
        print("💻 Using CPU for embeddings")
    
    # Load PubMedBERT for embeddings
    embedding_tokenizer = AutoTokenizer.from_pretrained('neuml/pubmedbert-base-embeddings')
    embedding_model = AutoModel.from_pretrained('neuml/pubmedbert-base-embeddings').to(device)
    print("✅ Loaded PubMedBERT embedding model")

def meanpooling(output, mask):
    """Mean pooling for BERT embeddings"""
    embeddings = output[0]
    mask = mask.unsqueeze(-1).expand(embeddings.size()).float()
    return torch.sum(embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

def get_embeddings(text: str):
    """Generate PubMedBERT embeddings for input text"""
    inputs = embedding_tokenizer(
        text, 
        padding=True, 
        truncation=True, 
        max_length=512, 
        return_tensors='pt'
    ).to(device)
    
    with torch.no_grad():
        output = embedding_model(**inputs)
    
    embeddings = meanpooling(output, inputs['attention_mask'])
    return embeddings.cpu().numpy()

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Biomedical Text Classifier API", 
        "status": "running",
        "categories": categories
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "embedding_model_loaded": embedding_model is not None,
        "device": str(device),
        "categories": categories
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_categories(input_data: TextInput):
    """
    Predict clinical categories for biomedical text
    
    Args:
        input_data: JSON with title and abstract fields
        
    Returns:
        PredictionResponse with predicted categories and probabilities
    """
    try:
        # Combine title and abstract
        full_text = f"{input_data.title} {input_data.abstract}"
        
        # Generate embeddings
        embeddings = get_embeddings(full_text)
        
        # Make predictions
        predictions = model.predict(embeddings)
        
        # Get decision function scores (not probabilities for SVC)
        try:
            decision_scores = model.decision_function(embeddings)
            # Convert to pseudo-probabilities using sigmoid
            probabilities = 1 / (1 + np.exp(-decision_scores[0]))
        except:
            # Fallback if decision_function not available
            probabilities = predictions[0].astype(float)
        
        # Format response
        predicted_categories = [cat for i, cat in enumerate(categories) if predictions[0][i] == 1]
        
        prob_dict = {cat: float(prob) for cat, prob in zip(categories, probabilities)}
        pred_dict = {cat: bool(pred) for cat, pred in zip(categories, predictions[0])}
        
        return PredictionResponse(
            categories=predicted_categories,
            probabilities=prob_dict,
            predictions=pred_dict
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict-form")
async def predict_categories_form(
    title: str = Form(...),
    abstract: str = Form(...)
):
    """
    Predict clinical categories using form data
    
    Args:
        title: Title of the biomedical text
        abstract: Abstract of the biomedical text
        
    Returns:
        Same as /predict endpoint
    """
    input_data = TextInput(title=title, abstract=abstract)
    return await predict_categories(input_data)

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    """
    Predict clinical categories for a CSV file with title and abstract columns
    
    Args:
        file: CSV file with 'title' and 'abstract' columns
        
    Returns:
        List of predictions for each row
    """
    try:
        # Read CSV file content
        contents = await file.read()
        
        # Use Polars to read CSV from bytes
        df = pl.read_csv(io.BytesIO(contents))
        
        # Check if required columns exist
        if 'title' not in df.columns or 'abstract' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'title' and 'abstract' columns")
        
        # Process each row
        results = []
        for i, row in enumerate(df.iter_rows(named=True), 1):
            try:
                title = row.get('title', '')
                abstract = row.get('abstract', '')
                
                # Generate prediction
                full_text = f"{title} {abstract}"
                embeddings = get_embeddings(full_text)
                predictions = model.predict(embeddings)
                
                # Get decision scores
                try:
                    decision_scores = model.decision_function(embeddings)
                    probabilities = 1 / (1 + np.exp(-decision_scores[0]))
                except Exception:
                    probabilities = predictions[0].astype(float)
                
                predicted_categories = [cat for j, cat in enumerate(categories) if predictions[0][j] == 1]
                prob_dict = {cat: float(prob) for cat, prob in zip(categories, probabilities)}
                pred_dict = {cat: bool(pred) for cat, pred in zip(categories, predictions[0])}
                
                results.append({
                    "row": i,
                    "title": title,
                    "abstract": abstract[:100] + "..." if len(abstract) > 100 else abstract,
                    "categories": predicted_categories,
                    "probabilities": prob_dict,
                    "predictions": pred_dict
                })
                
            except Exception as e:
                results.append({
                    "row": i,
                    "error": f"Error processing row: {str(e)}"
                })
        
        return {"predictions": results, "total_rows": len(df)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV processing error: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(inputs: List[TextInput]):
    """
    Batch prediction for multiple texts
    
    Args:
        inputs: List of TextInput objects
        
    Returns:
        List of predictions
    """
    try:
        results = []
        for input_data in inputs:
            result = await predict_categories(input_data)
            results.append(result)
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "app:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )
