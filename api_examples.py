"""Example client script calling every API endpoint using both GET and POST."""

import os
import requests

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

# Real PaySim1 test-set samples (1 fraud, 1 legitimate)
FRAUD_SAMPLE = {
    "step": 409,
    "type": "TRANSFER",
    "amount": 175972.28,
    "oldbalanceOrg": 175972.28,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

LEGITIMATE_SAMPLE = {
    "step": 393,
    "type": "CASH_OUT",
    "amount": 226595.71,
    "oldbalanceOrg": 0.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 471074.03,
    "newbalanceDest": 697669.74,
}


def call_endpoint(method: str, path: str, **kwargs) -> None:
    """Send an HTTP request and print the status code and JSON response."""
    url = f"{BASE_URL}{path}"
    response = requests.request(method, url, timeout=15, **kwargs)
    print(f"\n[{method}] {url} -> {response.status_code}")
    print(response.json())


def main() -> None:
    # 1. Root endpoint (GET and POST)
    call_endpoint("GET", "/")
    call_endpoint("POST", "/")

    # 2. Health check endpoint (GET and POST)
    call_endpoint("GET", "/health")
    call_endpoint("POST", "/health")

    # 3. Model info endpoint (GET and POST)
    call_endpoint("GET", "/model-info")
    call_endpoint("POST", "/model-info")

    # 4. Predict Fraud using GET (query parameters)
    call_endpoint("GET", "/predict", params=FRAUD_SAMPLE)

    # 5. Predict Fraud using POST (JSON body)
    call_endpoint("POST", "/predict", json=FRAUD_SAMPLE)

    # 6. Predict Legitimate using GET (query parameters)
    call_endpoint("GET", "/predict", params=LEGITIMATE_SAMPLE)

    # 7. Predict Legitimate using POST (JSON body)
    call_endpoint("POST", "/predict", json=LEGITIMATE_SAMPLE)


if __name__ == "__main__":
    main()
