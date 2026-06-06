from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .tshark_capture import Packet


@dataclass(frozen=True)
class FlowKey:
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str


@dataclass
class FlowStats:
    key: FlowKey
    start_time: float
    last_time: float
    last_eval_time: float = 0.0

    total_packets: int = 0
    total_bytes: int = 0

    fwd_packets: int = 0
    fwd_bytes: int = 0

    # Packet sizes
    packet_sizes: List[int] = field(default_factory=list)
    fwd_packet_sizes: List[int] = field(default_factory=list)

    # Inter-arrival times
    last_packet_time: Optional[float] = None
    iat_all: List[float] = field(default_factory=list)
    fwd_last_packet_time: Optional[float] = None
    fwd_iat: List[float] = field(default_factory=list)

    # TCP flags
    syn_count: int = 0
    ack_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    urg_count: int = 0

    # Forward data
    fwd_active_data_packets: int = 0

    def update(self, packet: Packet) -> None:
        t = packet.timestamp
        self.total_packets += 1
        self.total_bytes += packet.length
        self.fwd_packets += 1
        self.fwd_bytes += packet.length

        self.packet_sizes.append(packet.length)
        self.fwd_packet_sizes.append(packet.length)

        if self.last_packet_time is not None:
            self.iat_all.append(max(t - self.last_packet_time, 0.0))
        self.last_packet_time = t

        if self.fwd_last_packet_time is not None:
            self.fwd_iat.append(max(t - self.fwd_last_packet_time, 0.0))
        self.fwd_last_packet_time = t

        # Flags
        self.syn_count += packet.tcp_syn
        self.ack_count += packet.tcp_ack
        self.rst_count += packet.tcp_rst
        self.psh_count += packet.tcp_psh
        self.urg_count += packet.tcp_urg

        if packet.payload_length > 0:
            self.fwd_active_data_packets += 1

        self.last_time = t

    # ---- Feature computation ----
    def _safe_mean(self, values: List[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    def _safe_var(self, values: List[float]) -> float:
        if len(values) <= 1:
            return 0.0
        m = self._safe_mean(values)
        return float(sum((x - m) ** 2 for x in values) / len(values))

    def _safe_std(self, values: List[float]) -> float:
        return self._safe_var(values) ** 0.5

    def compute_feature_vector(self, feature_order: List[str]) -> List[float]:
        import math

        duration = max(self.last_time - self.start_time, 1e-3)
        total_flags = self.syn_count + self.ack_count + self.rst_count + self.psh_count + self.urg_count

        pkt_min = min(self.packet_sizes) if self.packet_sizes else 0.0
        pkt_max = max(self.packet_sizes) if self.packet_sizes else 0.0
        pkt_mean = self._safe_mean(self.packet_sizes)
        pkt_var = self._safe_var(self.packet_sizes)
        pkt_std = pkt_var ** 0.5

        fwd_min = min(self.fwd_packet_sizes) if self.fwd_packet_sizes else 0.0
        fwd_max = max(self.fwd_packet_sizes) if self.fwd_packet_sizes else 0.0
        fwd_mean = self._safe_mean(self.fwd_packet_sizes)

        flow_iat_mean = self._safe_mean(self.iat_all)
        flow_iat_std = self._safe_std(self.iat_all)
        flow_iat_max = max(self.iat_all) if self.iat_all else 0.0

        fwd_iat_mean = self._safe_mean(self.fwd_iat)
        fwd_iat_max = max(self.fwd_iat) if self.fwd_iat else 0.0
        fwd_iat_total = float(sum(self.fwd_iat)) if self.fwd_iat else 0.0

        # Idle / active approximations based on IAT threshold
        idle_threshold = 1.0
        idle_times = [x for x in self.iat_all if x > idle_threshold]
        active_times = [x for x in self.iat_all if x <= idle_threshold]
        idle_mean = self._safe_mean(idle_times)
        idle_std = self._safe_std(idle_times)
        idle_max = max(idle_times) if idle_times else 0.0
        active_mean = self._safe_mean(active_times)

        avg_packet_size = float(self.total_bytes) / self.total_packets if self.total_packets else 0.0
        packet_size_variance_ratio = pkt_var / (avg_packet_size + 1.0) if avg_packet_size or pkt_var else 0.0

        features = {
            # Bwd Packets/s (no backward tracking in this simplified flow)
            "Bwd Packets/s": 0.0,
            "Fwd_Bwd_Packet_Ratio": float(self.fwd_packets) / (1.0),
            "Packet Length Min": float(pkt_min),
            "Fwd Packet Length Min": float(fwd_min),
            "URG Flag Count": float(self.urg_count),
            "Down/Up Ratio": 0.0,
            "Avg Fwd Segment Size": float(self.fwd_bytes) / max(self.fwd_packets, 1),
            "Bwd Packet Length Max": 0.0,
            "Subflow Bwd Bytes": 0.0,
            "Fwd Packet Length Mean": float(fwd_mean),
            "Avg Bwd Segment Size": 0.0,
            "Bwd Packets Length Total": 0.0,
            "ACK_Flag_Ratio": float(self.ack_count) / (total_flags + 1.0),
            "Bwd Packet Length Mean": 0.0,
            "Init Bwd Win Bytes": 0.0,
            "Avg Packet Size": float(avg_packet_size),
            "Flow Packets/s": float(self.total_packets) / duration,
            "Packet Length Mean": float(pkt_mean),
            "Bwd IAT Max": 0.0,
            "ACK Flag Count": float(self.ack_count),
            "Init Fwd Win Bytes": 0.0,
            "Flow IAT Mean": float(flow_iat_mean),
            "Fwd IAT Mean": float(fwd_iat_mean),
            "Subflow Bwd Packets": 0.0,
            "Bwd Header Length": 0.0,
            "Fwd Packets Length Total": float(self.fwd_bytes),
            "Fwd IAT Max": float(fwd_iat_max),
            "Fwd Packets/s": float(self.fwd_packets) / duration,
            "Subflow Fwd Bytes": float(self.fwd_bytes),
            "Idle Std": float(idle_std),
            "Flow_Efficiency": float(self.total_packets) / (duration + 1e-3),
            "Packet_Size_Variance": float(packet_size_variance_ratio),
            "Fwd Packet Length Max": float(fwd_max),
            "Flow IAT Std": float(flow_iat_std),
            "Bwd IAT Mean": 0.0,
            "Packet Length Variance": float(pkt_var),
            "Fwd IAT Total": float(fwd_iat_total),
            "Flow IAT Max": float(flow_iat_max),
            "RST_Flag_Ratio": float(self.rst_count) / (total_flags + 1.0),
            "Flow Bytes/s": float(self.total_bytes) / duration,
            "Active_Idle_Ratio": float((active_mean + 1.0) / (idle_mean + 1.0)),
            "Idle Max": float(idle_max),
            "Fwd PSH Flags": float(self.psh_count),
            "Packet Length Max": float(pkt_max),
            "Packet Length Std": float(pkt_std),
            "Bwd IAT Total": 0.0,
            "Bytes_Per_Second": float(self.total_bytes) / duration,
            "Idle Mean": float(idle_mean),
            "Fwd Act Data Packets": float(self.fwd_active_data_packets),
            "Fwd Seg Size Min": float(fwd_min),
        }

        # Map to ordered vector
        return [features.get(name, 0.0) for name in feature_order]


class FlowAggregator:
    """Maintains per-flow statistics and decides when to evaluate flows."""

    def __init__(
        self,
        feature_order: List[str],
        min_packets: int = 20,
        eval_interval: float = 2.0,
        flow_timeout: float = 120.0,
    ) -> None:
        self.feature_order = feature_order
        self.min_packets = min_packets
        self.eval_interval = eval_interval
        self.flow_timeout = flow_timeout
        self.flows: Dict[FlowKey, FlowStats] = {}

    def _make_key(self, packet: Packet) -> FlowKey:
        return FlowKey(
            src_ip=packet.src_ip,
            dst_ip=packet.dst_ip,
            src_port=packet.src_port,
            dst_port=packet.dst_port,
            protocol=packet.protocol,
        )

    def process_packet(self, packet: Packet) -> List[Tuple[FlowStats, List[float]]]:
        """Update state with a new packet and return flows ready for evaluation."""
        key = self._make_key(packet)
        now = packet.timestamp

        if key not in self.flows:
            self.flows[key] = FlowStats(key=key, start_time=now, last_time=now)

        flow = self.flows[key]
        flow.update(packet)

        ready: List[Tuple[FlowStats, List[float]]] = []

        if flow.total_packets >= self.min_packets and (now - flow.last_eval_time) >= self.eval_interval:
            features = flow.compute_feature_vector(self.feature_order)
            flow.last_eval_time = now
            ready.append((flow, features))

        # Expire old flows
        self._expire_flows(now)

        return ready

    def _expire_flows(self, now: float) -> None:
        to_delete = [k for k, f in self.flows.items() if (now - f.last_time) > self.flow_timeout]
        for k in to_delete:
            del self.flows[k]
