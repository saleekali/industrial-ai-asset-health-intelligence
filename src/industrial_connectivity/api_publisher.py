
import argparse
import json
import time

from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.industrial_connectivity.simulator import (
    generate_machine_reading,
)


def send_reading(api_url: str, reading) -> dict:
    """Send one simulated machine reading to FastAPI."""

    payload = reading.model_dump(mode="json")

    request = Request(
        url=f"{api_url.rstrip('/')}/industrial/machines/readings",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=10) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

            if response.status != 200:
                raise RuntimeError(
                    f"Unexpected API status: {response.status}"
                )

            return result

    except HTTPError as exc:
        error_body = exc.read().decode(
            "utf-8",
            errors="replace",
        )
        raise RuntimeError(
            f"API returned HTTP {exc.code}: {error_body}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Could not connect to API: {exc.reason}"
        ) from exc


def main():
    parser = argparse.ArgumentParser(
        description="HTTP industrial machine telemetry publisher."
    )

    parser.add_argument("--machine-id", default="MOTOR-001")
    parser.add_argument(
        "--condition",
        choices=["normal", "warning", "critical"],
        default="normal",
    )
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero.")

    if args.count < 0:
        parser.error("--count cannot be negative.")

    print("INDUSTRIAL MACHINE HTTP PUBLISHER")
    print(f"Machine: {args.machine_id}")
    print(f"Condition: {args.condition}")
    print(f"API: {args.api_url}")

    sent = 0

    try:
        while args.count == 0 or sent < args.count:

            reading = generate_machine_reading(
                machine_id=args.machine_id,
                condition=args.condition,
            )

            result = send_reading(args.api_url, reading)
            sent += 1

            print(
                f"[{sent}] SENT | "
                f"Machine: {result['machine_id']} | "
                f"Vibration: {reading.vibration_rms_g:.3f} g | "
                f"Temperature: {reading.temperature_c:.1f} C"
            )

            if args.count == 0 or sent < args.count:
                time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nHTTP publisher stopped.")

    print(f"Total readings sent: {sent}")


if __name__ == "__main__":
    main()
