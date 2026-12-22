
import argparse
import json
import random
import time

from datetime import datetime, timezone

from src.industrial_connectivity.schemas import MachineSensorData


CONDITIONS = ["normal", "warning", "critical"]


def generate_machine_reading(
    machine_id: str = "MOTOR-001",
    machine_type: str = "Industrial Electric Motor",
    condition: str = "normal",
) -> MachineSensorData:
    """Generate simulated industrial machine telemetry."""

    if condition not in CONDITIONS:
        raise ValueError(
            "Condition must be normal, warning, or critical."
        )

    if condition == "normal":
        vibration = random.uniform(0.10, 0.35)
        temperature = random.uniform(35, 65)
        pressure = random.uniform(2.0, 4.0)
        current = random.uniform(4.0, 8.0)
        rpm = random.uniform(1400, 1500)

    elif condition == "warning":
        vibration = random.uniform(0.50, 0.90)
        temperature = random.uniform(70, 85)
        pressure = random.uniform(4.0, 5.0)
        current = random.uniform(8.0, 11.0)
        rpm = random.uniform(1300, 1450)

    else:
        vibration = random.uniform(1.0, 1.8)
        temperature = random.uniform(90, 110)
        pressure = random.uniform(5.0, 7.0)
        current = random.uniform(11.0, 15.0)
        rpm = random.uniform(1100, 1350)

    return MachineSensorData(
        machine_id=machine_id,
        machine_type=machine_type,
        timestamp=datetime.now(timezone.utc),
        vibration_rms_g=round(vibration, 4),
        temperature_c=round(temperature, 2),
        pressure_bar=round(pressure, 2),
        motor_current_a=round(current, 2),
        rotational_speed_rpm=round(rpm, 2),
        operating_status="RUNNING",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Industrial AI MQTT machine simulator"
    )

    parser.add_argument("--machine-id", default="MOTOR-001")
    parser.add_argument(
        "--condition",
        choices=CONDITIONS,
        default="normal",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="Number of readings. Use 0 for continuous simulation.",
    )
    parser.add_argument(
        "--transport",
        choices=["mqtt", "http"],
        default="mqtt",
        help="Telemetry transport.",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero.")

    if args.count < 0:
        parser.error("--count cannot be negative.")

    print("=" * 60)
    print("INDUSTRIAL AI - MACHINE TELEMETRY SIMULATOR")
    print("=" * 60)
    print(f"Machine ID : {args.machine_id}")
    print(f"Condition  : {args.condition}")
    print(f"Transport  : {args.transport.upper()}")
    print(f"Interval   : {args.interval} seconds")
    print(f"Count      : {args.count or 'Continuous'}")
    print("Press CTRL+C to stop.")
    print("=" * 60)

    if args.transport == "mqtt":
        from src.industrial_connectivity.mqtt_client import (
            publish_reading,
        )
        send_reading = publish_reading
    else:
        from src.industrial_connectivity.api_publisher import (
            send_reading as http_send_reading,
        )

        def send_reading(reading):
            return http_send_reading(args.api_url, reading)

    sent = 0

    try:
        while args.count == 0 or sent < args.count:

            reading = generate_machine_reading(
                machine_id=args.machine_id,
                condition=args.condition,
            )

            try:
                result = send_reading(reading)
                sent += 1

                print(
                    f"[{sent}] PUBLISHED | "
                    f"Machine: {reading.machine_id} | "
                    f"Transport: {args.transport.upper()} | "
                    f"Condition: {args.condition.upper()} | "
                    f"Vibration: {reading.vibration_rms_g:.3f} g | "
                    f"Temperature: {reading.temperature_c:.1f} C"
                )

            except Exception as exc:
                print(f"[ERROR] Publishing failed: {exc}")

                if args.count != 0:
                    raise

            if args.count == 0 or sent < args.count:
                time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nMachine simulation stopped.")

    print(f"\nTotal readings successfully published: {sent}")


if __name__ == "__main__":
    main()
