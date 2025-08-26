"""
Test script for the biomedical text classification API
"""

import requests
import json

# API endpoint
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_json_prediction():
    """Test JSON prediction endpoint"""
    test_data = {
        "title": "Alzheimer's disease and cognitive decline in elderly patients",
        "abstract": "This study examines the progression of Alzheimer's disease in a cohort of elderly patients. We analyzed cognitive function tests and brain imaging data to understand the neurological changes associated with dementia. The results show significant correlations between amyloid plaques and memory loss in affected individuals."
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=test_data)
    print("JSON Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_csv_upload():
    """Test CSV file upload endpoint"""
    # Upload the CSV file
    with open("test_data.csv", "rb") as f:
        files = {"file": ("test_data.csv", f, "text/csv")}
        response = requests.post(f"{BASE_URL}/predict-csv", files=files)
    
    print("CSV Upload Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_batch_prediction():
    """Test batch prediction endpoint"""
    batch_data = [
        {
            "title": "Breast cancer treatment with chemotherapy",
            "abstract": "This clinical trial evaluates the efficacy of combination chemotherapy in treating advanced breast cancer. Patients received multiple cycles of treatment with significant tumor reduction observed in 70% of cases."
        },
        {
            "title": "Liver cirrhosis progression in chronic hepatitis C",
            "abstract": "We studied the development of liver cirrhosis in patients with chronic hepatitis C infection. The progression to advanced liver disease was monitored through biopsy and blood tests over a 5-year period."
        }
    ]
    
    response = requests.post(f"{BASE_URL}/predict-batch", json=batch_data)
    print("Batch Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()

if __name__ == "__main__":
    print("Testing Biomedical Text Classification API")
    print("=" * 50)
    
    try:
        test_health_check()
        test_json_prediction()
        test_csv_upload()
        test_batch_prediction()
        
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the API server.")
        print("Make sure the server is running with: python app.py")
    except Exception as e:
        print(f"❌ Error: {e}")
