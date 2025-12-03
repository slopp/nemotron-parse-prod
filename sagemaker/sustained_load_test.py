import boto3
import json
import time
import threading
import base64
import mimetypes
import os
from pathlib import Path
from loguru import logger

# Configuration
ENDPOINT_NAME = "nemotron-parse" 
REGION_NAME = boto3.Session().region_name or "us-east-1"
DURATION_MINUTES = 10   # 10 minutes of test time
TARGET_RPM = 10         # Reduced to 10 RPM (1 req every 6 seconds)
TOTAL_REQUESTS = 100    # 10 mins * 10 rpm
IMAGE_FILENAME = 'data/test.png'
LOG_FILENAME = f'logs/steady_load_test.log'

# Ensure logs directory exists
if not os.path.exists('logs'):
    os.makedirs('logs')

logger.add(LOG_FILENAME)

# Initialize Boto3 Client
session = boto3.Session(region_name=REGION_NAME)
client = session.client("sagemaker-runtime")

def encode_file_to_base64(file_path):
    """Encode a local media file to base64"""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    
    mime_type, _ = mimetypes.guess_type(file_path)
    if mime_type is None:
        mime_type = "image/png"
    
    with open(file_path, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_string}"

def send_inference_request(req_id, payload_json):
    """Send a single request"""
    start = time.time()
    try:
        client.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            Body=payload_json,
            ContentType="application/json",
            Accept="application/json"
        )
        duration = time.time() - start
        logger.info(f"✅ Req {req_id}: Success ({duration:.2f}s)")
    except Exception as e:
        duration = time.time() - start
        logger.error(f"❌ Req {req_id}: Failed ({duration:.2f}s) - {e}")

def run_steady_load():
    logger.info(f"🚀 Starting GENTLE load test")
    logger.info(f"🎯 Target Rate: {TARGET_RPM} req/min (1 req every {60/TARGET_RPM}s)")
    logger.info(f"🛑 Request Cap: {TOTAL_REQUESTS}")
    
    # Prepare Payload
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, IMAGE_FILENAME)
    
    if not os.path.exists(image_path):
        logger.error(f"❌ Image not found: {image_path}")
        return

    try:
        image_data_url = encode_file_to_base64(image_path)
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        return

    payload = {
        "model": "nvidia/nemotron-parse",
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_data_url}}]}
        ],
        "max_tokens": 1000,
    }
    payload_json = json.dumps(payload)

    # Calculate interval
    interval = 60.0 / TARGET_RPM
    
    logger.info(f"⚡ Sending 1 request every {interval} seconds...")
    
    for i in range(TOTAL_REQUESTS):
        loop_start = time.time()
        
        # Launch request in a separate thread
        t = threading.Thread(target=send_inference_request, args=(i+1, payload_json))
        t.start()
        
        # Sleep to maintain rate
        elapsed = time.time() - loop_start
        sleep_time = max(0, interval - elapsed)
        time.sleep(sleep_time)

    logger.success(f"🎉 Load Test Complete. Sent {TOTAL_REQUESTS} requests.")

if __name__ == "__main__":
    run_steady_load()
