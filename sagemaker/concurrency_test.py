import boto3
import json
import time
import concurrent.futures
import base64
import mimetypes
import os
from pathlib import Path
from loguru import logger

# Configuration
ENDPOINT_NAME = "nemotron-parse" # Defaults to the name used in the notebook
REGION_NAME = boto3.Session().region_name or "us-east-1"
CONCURRENT_REQUESTS = 40
IMAGE_FILENAME = 'data/test.png'
LOG_FILENAME = f'logs/concurrency_test_{CONCURRENT_REQUESTS}.log'

# create the log directory if it doesn't exist
if not os.path.exists('logs'):
    os.makedirs('logs')

# add the log file to the logger
logger.add(LOG_FILENAME)

# Initialize Boto3 Client
session = boto3.Session(region_name=REGION_NAME)
client = session.client("sagemaker-runtime")

def encode_file_to_base64(file_path):
    """Encode a local media file to base64 for airgapped environment"""
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    # Guess the MIME type based on the file extension
    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        mime_type = "image/png"
    
    with open(file_path, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_string}"

def send_inference_request(request_id, payload_json):
    """Function to send a single request to the endpoint"""
    start_time = time.time()
    try:
        response = client.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            Body=payload_json,
            ContentType="application/json",
            Accept="application/json"
        )
        # Read response to ensure request fully completed
        _ = response['Body'].read()
        duration = time.time() - start_time
        return {"id": request_id, "status": "SUCCESS", "duration": duration}
    except Exception as e:
        duration = time.time() - start_time
        return {"id": request_id, "status": "FAILED", "error": str(e), "duration": duration}

def run_stress_test():
    logger.info(f"🚀 Preparing stress test for endpoint: {ENDPOINT_NAME}")
    logger.info(f"📍 Region: {REGION_NAME}")
    logger.info(f"📍 Image: {IMAGE_FILENAME}")
    logger.info(f"📏 Concurrent Requests: {CONCURRENT_REQUESTS}")
    
    # Determine script directory to find the image
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, IMAGE_FILENAME)
    
    # Check if image exists
    if not os.path.exists(image_path):
        logger.error(f"❌ Error: {IMAGE_FILENAME} not found at {image_path}.")
        logger.error("Please upload the test image or ensure it is in the same folder as this script.")
        return

    # 1. Prepare the payload
    try:
        image_data_url = encode_file_to_base64(image_path)
    except Exception as e:
        logger.error(f"Error preparing image: {e}")
        return

    payload_model = "nvidia/nemotron-parse"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_url}}
            ]
        }
    ]

    payload = {
        "model": payload_model,
        "messages": messages,
        "max_tokens": 1000,
    }
    
    payload_json = json.dumps(payload)
    
    logger.info(f"🚀 Starting stress test with {CONCURRENT_REQUESTS} concurrent requests...")
    start_test = time.time()

    # 2. Launch requests in parallel
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as executor:
        # Submit all tasks at once
        future_to_req = {executor.submit(send_inference_request, i, payload_json): i for i in range(CONCURRENT_REQUESTS)}
        
        for future in concurrent.futures.as_completed(future_to_req):
            results.append(future.result())

    total_time = time.time() - start_test

    # 3. Analyze results
    success_count = sum(1 for r in results if r["status"] == "SUCCESS")
    fail_count = sum(1 for r in results if r["status"] == "FAILED")

    logger.success(f"🎉 Test Complete in {total_time:.2f}s")
    logger.debug(f"✅ Successful: {success_count}/{CONCURRENT_REQUESTS}")
    logger.debug(f"❌ Failed:     {fail_count}/{CONCURRENT_REQUESTS}")
    if success_count == CONCURRENT_REQUESTS:
        logger.debug(f"📊 Average request time (calculated only if 100% success): {total_time/CONCURRENT_REQUESTS:.2f}s")

    if fail_count > 0:
        logger.error("\nSample Errors:")
        for r in results:
            if r["status"] == "FAILED":
                logger.error(f" - Request {r['id']}: {r['error']}")

if __name__ == "__main__":
    run_stress_test()

