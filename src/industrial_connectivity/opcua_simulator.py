
import argparse
import asyncio
import logging
import random

from asyncua import Server, ua

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("industrial-opcua-simulator")

NAMESPACE_URI = "urn:industrial-ai:asset-health"

MACHINE_ID = "OPCUA-MOTOR-001"

INITIAL_VALUES = {
    "Machine.VibrationRMS": 0.25,
    "Machine.Temperature": 45.0,
    "Machine.Pressure": 3.0,
    "Machine.MotorCurrent": 5.5,
    "Machine.RotationalSpeed": 1450.0,
    "Machine.OperatingStatus": "RUNNING",
}


async def main():
    parser = argparse.ArgumentParser(
        description="Industrial AI OPC UA simulated machine server"
    )

    parser.add_argument(
        "--endpoint",
        default="opc.tcp://127.0.0.1:4840/industrial-ai/server/",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--condition",
        choices=["normal", "warning", "critical"],
        default="normal",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero.")

    server = Server()

    await server.init()
    server.set_endpoint(args.endpoint)
    server.set_server_name("Industrial AI OPC UA Simulator")

    namespace_index = await server.register_namespace(
        NAMESPACE_URI
    )

    objects = server.nodes.objects

    machine = await objects.add_object(
        namespace_index,
        MACHINE_ID,
    )

    nodes = {}

    for name, value in INITIAL_VALUES.items():
        node = await machine.add_variable(
            ua.NodeId(name, namespace_index),
            name.split(".")[-1],
            value,
        )

        await node.set_writable()
        nodes[name] = node

    print("=" * 60)
    print("INDUSTRIAL AI - OPC UA SIMULATOR")
    print("=" * 60)
    print(f"Endpoint  : {args.endpoint}")
    print(f"Machine   : {MACHINE_ID}")
    print(f"Condition : {args.condition}")
    print(f"Namespace : {namespace_index}")
    print("=" * 60)

    print("\nOPC UA Node IDs:")

    for name, node in nodes.items():
        print(f"{name}: {node.nodeid.to_string()}")

    print("\nStarting OPC UA server...")

    try:
        async with server:
            print("OPC UA server is running.")

            while True:
                if args.condition == "normal":
                    vibration = random.uniform(0.10, 0.35)
                    temperature = random.uniform(35, 65)
                    pressure = random.uniform(2.0, 4.0)
                    current = random.uniform(4.0, 8.0)
                    rpm = random.uniform(1400, 1500)

                elif args.condition == "warning":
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

                values = {
                    "Machine.VibrationRMS": round(vibration, 4),
                    "Machine.Temperature": round(temperature, 2),
                    "Machine.Pressure": round(pressure, 2),
                    "Machine.MotorCurrent": round(current, 2),
                    "Machine.RotationalSpeed": round(rpm, 2),
                    "Machine.OperatingStatus": "RUNNING",
                }

                for name, value in values.items():
                    await nodes[name].write_value(value)

                logger.info(
                    "Machine=%s | Condition=%s | Vibration=%.3f g | Temperature=%.1f C",
                    MACHINE_ID,
                    args.condition.upper(),
                    vibration,
                    temperature,
                )

                await asyncio.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nOPC UA simulator stopped.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
