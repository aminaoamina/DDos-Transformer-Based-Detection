from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import urllib.error
import urllib.request
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch

from captures.flow_aggregator import FlowAggregator
from captures.tshark_capture import TSharkLiveCapture
from models.ddos_transformer_runtime import DDoSRuntimeModel


DEFAULT_APP_HOST = os.getenv("APP_HOST", "10.0.10.50")
DEFAULT_APP_PORT = int(os.getenv("APP_PORT", "8000"))
DEFAULT_POST_URL = os.getenv(
    "DDOS_ALERT_POST_URL",
    f"http://{DEFAULT_APP_HOST}:{DEFAULT_APP_PORT}/ddos-alerts",
)


def _protocol_name(proto_str: str) -> str:
    """Map IP protocol number to a human readable name (TCP/UDP/etc.)."""

    try:
        proto = int(proto_str)
    except ValueError:
        return proto_str or "unknown"

    mapping = {
        6: "TCP",
        17: "UDP",
        1: "ICMP",
    }
    return mapping.get(proto, str(proto))


def _post_json(url: str, payload: dict, timeout: int = 30) -> Optional[str]:
    """Send JSON payload to the given URL.

    Kept local to avoid import-path issues when running this script
    directly from the DDos folder.
    """

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime DDoS detection using a Transformer model and tshark capture.",
    )
    parser.add_argument(
        "--interface",
        "-i",
        default="enigma",
        help="Network interface name to capture from (as seen by tshark)",
    )
    parser.add_argument(
        "--tshark",
        default="tshark",
        help="Path to tshark executable (defaults to 'tshark' in PATH)",
    )
    parser.add_argument(
        "--checkpoint",
        "-c",
        default=str(Path("models") / "binary_ddos_transformer.pth"),
        help="Path to the trained binary DDoS Transformer checkpoint (.pth)",
    )
    parser.add_argument(
        "--attack-threshold",
        "-t",
        type=float,
        default=0.5,
        help="Probability threshold above which a flow is considered an attack",
    )
    parser.add_argument(
        "--min-packets",
        type=int,
        default=5,
        help="Minimum packets per flow before running detection",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=32,
        help="Sequence length used for the Transformer (must match training)",
    )
    parser.add_argument(
        "--eval-interval",
        type=float,
        default=1.0,
        help="Minimum seconds between re-evaluating the same flow",
    )
    parser.add_argument(
        "--flow-timeout",
        type=float,
        default=120.0,
        help="Seconds of inactivity after which a flow is discarded",
    )
    parser.add_argument(
        "--victim-ip",
        type=str,
        default=None,
        help=(
            "Optional protected/victim IP. If set, alerts will mark the other "
            "endpoint in the flow as the attack source and this one as victim."
        ),
    )
    parser.add_argument(
        "--post-url",
        type=str,
        default=DEFAULT_POST_URL,
        help=(
            "HTTP endpoint to POST JSON alerts to. "
            "Defaults to http://<APP_HOST>:<APP_PORT>/ddos-alerts or the value "
            "of DDOS_ALERT_POST_URL if set."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found at {checkpoint_path}")
        sys.exit(1)

    print("========================================")
    print("  Realtime DDoS Detection (Transformer)  ")
    print("========================================")
    print(f"Interface        : {args.interface}")
    print(f"TShark           : {args.tshark}")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Attack threshold : {args.attack_threshold}")
    print(f"Min packets/flow : {args.min_packets}")
    print(f"Sequence length  : {args.sequence_length}")
    if args.victim_ip:
        print(f"Victim IP        : {args.victim_ip}")
    print(f"Alert POST URL   : {args.post_url}")
    print("----------------------------------------")

    # Load model runtime (architecture + weights + scaler + feature order)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_model = DDoSRuntimeModel.load_from_checkpoint(checkpoint_path, device=device)

    print(f"Loaded model on device: {device}")
    print(f"Number of features   : {len(runtime_model.selected_features)}")

    # Setup flow aggregator and tshark capture
    aggregator = FlowAggregator(
        feature_order=runtime_model.selected_features,
        min_packets=args.min_packets,
        eval_interval=args.eval_interval,
        flow_timeout=args.flow_timeout,
    )
    capture = TSharkLiveCapture(interface=args.interface, tshark_path=args.tshark)

    # Track which flows we have already alerted on to avoid spamming
    alerted_flows: set[str] = set()

    stop_requested = False

    def _signal_handler(signum, frame):  # type: ignore[override]
        nonlocal stop_requested
        stop_requested = True
        print("\n[INFO] Stop signal received, shutting down...")

    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    print("[INFO] Starting live capture. Press Ctrl+C to stop.")

    try:
        for packet in capture.packets():
            if stop_requested:
                break

            ready_flows = aggregator.process_packet(packet)

            for flow_stats, features in ready_flows:
                try:
                    attack_prob, anomaly = runtime_model.predict_proba(
                        features, sequence_length=args.sequence_length
                    )
                except Exception as exc:  # Guard against numerical/shape issues
                    print(f"[WARN] Skipping flow due to inference error: {exc}")
                    continue

                proto_label = _protocol_name(flow_stats.key.protocol)

                flow_id = (
                    f"{flow_stats.key.src_ip}:{flow_stats.key.src_port} -> "
                    f"{flow_stats.key.dst_ip}:{flow_stats.key.dst_port} ({proto_label})"
                )

                if args.victim_ip:
                    if flow_stats.key.dst_ip == args.victim_ip:
                        attack_source_ip = flow_stats.key.src_ip
                        victim_ip_for_alert = flow_stats.key.dst_ip
                    elif flow_stats.key.src_ip == args.victim_ip:
                        attack_source_ip = flow_stats.key.dst_ip
                        victim_ip_for_alert = flow_stats.key.src_ip
                    else:
                        attack_source_ip = flow_stats.key.src_ip
                        victim_ip_for_alert = flow_stats.key.dst_ip
                else:
                    attack_source_ip = flow_stats.key.src_ip
                    victim_ip_for_alert = flow_stats.key.dst_ip

                if attack_prob >= args.attack_threshold:
                    if flow_id not in alerted_flows:
                        alerted_flows.add(flow_id)
                        ts_str = datetime.fromtimestamp(flow_stats.last_time).isoformat(sep=" ")
                        print(
                            "[ALERT] Potential DDoS attack detected!\n"
                            f"        Timestamp   : {ts_str}\n"
                            f"        Flow        : {flow_id}\n"
                            f"        Attack Src  : {attack_source_ip}\n"
                            f"        Victim IP   : {victim_ip_for_alert}\n"
                            f"        Protocol    : {proto_label} ({flow_stats.key.protocol})\n"
                            f"        Packets     : {flow_stats.total_packets}\n"
                            f"        Duration    : {flow_stats.last_time - flow_stats.start_time:.3f} s\n"
                            f"        Attack prob : {attack_prob:.4f}\n"
                            f"        Anomaly     : {anomaly:.4f}",
                        )
                        if args.post_url:
                            alert_payload = {
                                "event_type": "ddos",
                                "timestamp": ts_str,
                                "flow_id": flow_id,
                                "attack_probability": float(attack_prob),
                                "anomaly_score": float(anomaly),
                                "attack_source_ip": attack_source_ip,
                                "victim_ip": victim_ip_for_alert,
                                "protocol": {
                                    "name": proto_label,
                                    "number": flow_stats.key.protocol,
                                },
                                "flow": {
                                    "src_ip": flow_stats.key.src_ip,
                                    "src_port": flow_stats.key.src_port,
                                    "dst_ip": flow_stats.key.dst_ip,
                                    "dst_port": flow_stats.key.dst_port,
                                },
                                "stats": {
                                    "total_packets": flow_stats.total_packets,
                                    "total_bytes": flow_stats.total_bytes,
                                    "duration_seconds": float(
                                        flow_stats.last_time - flow_stats.start_time
                                    ),
                                },
                            }
                            try:
                                _post_json(args.post_url, alert_payload)
                                print(f"        [POSTED] Alert JSON to {args.post_url}")
                            except Exception as exc:  # noqa: BLE001
                                print(
                                    f"        [WARN] Failed to POST alert to {args.post_url}: {exc}"
                                )
                else:
                    # For debugging / tuning, you can uncomment this to see benign flows
                    # print(f"[INFO] Flow {flow_id} benign (p={attack_prob:.3f})")
                    pass

            if stop_requested:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user, exiting...")

    except Exception as e:
        print(f"[ERROR] Unexpected error in main loop: {e}")

    finally:
        print("[INFO] Realtime detector stopped.")


if __name__ == "__main__":
    main()
