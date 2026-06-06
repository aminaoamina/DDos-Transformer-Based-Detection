# DDos Transformer-Based Detection

A real-time DDoS detection project that uses a Transformer-based model to identify distributed denial-of-service patterns in network flow data.

## Overview

This repository contains a live DDoS detection pipeline built around a binary Transformer model. It captures network traffic via `tshark`, aggregates flow statistics, converts those statistics into a feature vector, and then uses a Transformer-based classifier to estimate attack probability and anomaly score.

The project also includes support for normalizing Wazuh DDoS alerts and generating SOC recommendation prompts for related alerts.

## Key components

- `realtime_ddos_detector.py`
  - Main entry point for live detection.
  - Loads a Transformer model checkpoint from `models/binary_ddos_transformer.pth`.
  - Captures packets from a network interface with `tshark`.
  - Aggregates per-flow statistics and runs inference.
  - Prints alerts and optionally posts JSON payloads to a configured HTTP endpoint.

- `captures/tshark_capture.py`
  - Wraps `tshark` live capture to parse packet fields.
  - Produces `Packet` objects containing timestamp, IPs, ports, protocol, packet length, payload length, and TCP flags.

- `captures/flow_aggregator.py`
  - Maintains per-flow statistics and expiration.
  - Computes feature vectors from flow metrics such as packet sizes, inter-arrival times, TCP flag ratios, and throughput.

- `models/ddos_transformer_runtime.py`
  - Transformer inference architecture.
  - Loads model configuration, checkpoint weights, feature ordering, and scaler parameters.
  - Produces `attack_probability` and `anomaly_score` for each evaluated flow.

- `normalize.py`
  - Normalizes Wazuh DDoS alert payloads into a common alert format.

- `recommendation.py`
  - Builds a prompt for an LLM-based SOC recommendation engine.
  - Uses both Wazuh alert data and model alert data to produce analyst guidance.

- `notebooks/ddos_binary_transformer_model.ipynb`
  - Model development notebook for Transformer training and analysis.

## Requirements

- Python 3.10+ (required for modern type syntax in the code)
- PyTorch (`torch`)
- `tshark` installed and available in PATH, or provide the full path with `--tshark`
- Network capture permissions for the chosen interface
- Access to the parent `incidents.common` package or installation in the active Python environment

## Setup

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install torch
   ```

   > If you have a `requirements.txt` elsewhere in the larger project, install that as well.

3. Ensure `tshark` is installed and the command works:

   ```bash
   tshark -v
   ```

4. Confirm the model checkpoint exists:

   ```bash
   dir models\binary_ddos_transformer.pth
   ```

## Running real-time detection

Run the detector from the repository root:

```bash
python realtime_ddos_detector.py --interface <YOUR_INTERFACE> --checkpoint models/binary_ddos_transformer.pth --post-url http://localhost:8000/ddos-alerts
```

Common options:

- `--interface`, `-i`: network interface for capture
- `--tshark`: path to the `tshark` executable
- `--checkpoint`, `-c`: model checkpoint path
- `--attack-threshold`, `-t`: probability threshold for alerts
- `--min-packets`: minimum number of packets before evaluating a flow
- `--sequence-length`: sequence length used by the Transformer
- `--flow-timeout`: how long inactive flows are kept
- `--victim-ip`: optional protected IP to label attacker and victim correctly

## Notes

- The Transformer architecture is designed to learn patterns from network flow features, not raw packet payloads.
- `recommendation.py` relies on an LLM client and expects Wazuh-style normalized alerts.
- The code depends on `incidents.common` helper modules, so run it in an environment where that package is available.