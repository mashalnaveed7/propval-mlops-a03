import json
import os
import time
import urllib.request
import urllib.error

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

def lambda_handler(event, context):
    start = time.time()

    try:
        body = event.get("body", {})
        if isinstance(body, str):
            body = json.loads(body)

        missing = [key for key in FEATURES if key not in body]
        if missing:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({
                    "error": "Missing required features",
                    "missing": missing
                })
            }

        base_url = os.environ["EC2_API_URL"].rstrip("/")
        payload = json.dumps(body).encode("utf-8")

        request = urllib.request.Request(
            base_url + "/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=20) as response:
            result = response.read().decode("utf-8")
            status = response.status

        latency_ms = round((time.time() - start) * 1000, 2)
        print(json.dumps({
            "status": status,
            "latency_ms": latency_ms
        }))

        return {
            "statusCode": status,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "ec2_response": json.loads(result),
                "proxy_latency_ms": latency_ms
            })
        }

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        print(f"EC2 HTTP error: {error.code}; {details}")
        return {
            "statusCode": error.code,
            "body": details
        }

    except Exception as error:
        latency_ms = round((time.time() - start) * 1000, 2)
        print(f"Lambda error: {error}; latency_ms={latency_ms}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(error)})
        }
