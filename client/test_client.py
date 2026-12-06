import argparse
import time
import requests

VALID_INPUT = {
    "MedInc": 5.5,
    "HouseAge": 25,
    "AveRooms": 6,
    "AveBedrms": 1.2,
    "Population": 1000,
    "AveOccup": 3,
    "Latitude": 34.05,
    "Longitude": -118.25
}


def test_endpoint(name, method, url, expected_status=200, **kwargs):
    start = time.perf_counter()

    try:
        response = requests.request(method, url, timeout=30, **kwargs)
        latency = (time.perf_counter() - start) * 1000

        passed = response.status_code == expected_status
        status = "PASS" if passed else "FAIL"

        print(
            f"[{status}] {name} | "
            f"Status: {response.status_code} | "
            f"Latency: {latency:.2f} ms"
        )

        if not passed:
            print("Response:", response.text[:500])

        return passed, response

    except requests.RequestException as error:
        print(f"[FAIL] {name} | Error: {error}")
        return False, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000"
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    results = []

    print("\n===== PropVal API Automated Tests =====\n")

    # 1. Health check
    passed, _ = test_endpoint(
        "Health Check", "GET", f"{base_url}/health"
    )
    results.append(passed)

    # 2. Model information
    passed, _ = test_endpoint(
        "Model Information", "GET", f"{base_url}/model/info"
    )
    results.append(passed)

    # 3. Three valid predictions
    for number in range(1, 4):
        passed, _ = test_endpoint(
            f"Valid Prediction {number}",
            "POST",
            f"{base_url}/predict",
            json=VALID_INPUT
        )
        results.append(passed)

    # 4. Invalid input should return 422
    invalid_input = VALID_INPUT.copy()
    invalid_input["MedInc"] = -5

    passed, _ = test_endpoint(
        "Invalid Input Validation",
        "POST",
        f"{base_url}/predict",
        expected_status=422,
        json=invalid_input
    )
    results.append(passed)

    # 5. Batch prediction with 3 records
    batch_data = {
        "records": [
            VALID_INPUT,
            {**VALID_INPUT, "MedInc": 4.2},
            {**VALID_INPUT, "MedInc": 6.1}
        ]
    }

    passed, _ = test_endpoint(
        "Batch Prediction (3 records)",
        "POST",
        f"{base_url}/predict/batch",
        json=batch_data
    )
    results.append(passed)

    # 6. Monitoring statistics
    passed, _ = test_endpoint(
        "Monitoring Statistics",
        "GET",
        f"{base_url}/stats"
    )
    results.append(passed)

    # 7. Model reload
    passed, _ = test_endpoint(
        "Model Reload",
        "POST",
        f"{base_url}/model/reload"
    )
    results.append(passed)

    total = len(results)
    successful = sum(results)

    print("\n===== Test Summary =====")
    print(f"Total Tests: {total}")
    print(f"Passed: {successful}")
    print(f"Failed: {total - successful}")

    if successful == total:
        print("Result: ALL TESTS PASSED")
    else:
        print("Result: SOME TESTS FAILED")


if __name__ == "__main__":
    main()
