from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from typing import Generator, Iterable, List, Optional


@dataclass
class Packet:
    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    length: int
    payload_length: int
    tcp_syn: int
    tcp_ack: int
    tcp_rst: int
    tcp_psh: int
    tcp_urg: int


class TSharkLiveCapture:
    """Live packet capture using tshark on a given interface.

    This uses `tshark -T fields` to output a single line per packet that we parse
    into a Packet object. It is designed to be simple and robust for realtime
    analytics, not a complete wrapper around all tshark features.
    """

    def __init__(
        self,
        interface: str,
        tshark_path: str = "tshark",
        capture_filter: Optional[str] = None,
    ) -> None:
        self.interface = interface
        self.tshark_path = tshark_path
        self.capture_filter = capture_filter

    def _build_command(self) -> List[str]:
        # We output tab-separated fields for easy parsing.
        fields = [
            "frame.time_epoch",
            "ip.src",
            "ip.dst",
            "ip.proto",
            "tcp.srcport",
            "tcp.dstport",
            "udp.srcport",
            "udp.dstport",
            "frame.len",
            "tcp.len",
            "tcp.flags.syn",
            "tcp.flags.ack",
            "tcp.flags.reset",
            "tcp.flags.push",
            "tcp.flags.urg",
        ]

        cmd: List[str] = [
            self.tshark_path,
            "-i",
            self.interface,
            "-n",  # no name resolution
            "-l",  # line-buffered output
            "-T",
            "fields",
            "-E",
            "separator=\t",
            "-E",
            "header=y",
            "-E",
            "quote=n",
        ]

        for f in fields:
            cmd.extend(["-e", f])

        if self.capture_filter:
            cmd.extend(["-f", self.capture_filter])

        return cmd

    def packets(self) -> Generator[Packet, None, None]:
        cmd = self._build_command()

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except FileNotFoundError as e:
            print(
                f"[ERROR] tshark executable not found: {self.tshark_path}. "
                "Ensure Wireshark/tshark is installed and in PATH.",
                file=sys.stderr,
            )
            raise e

        assert proc.stdout is not None

        # Skip header line
        header = proc.stdout.readline()
        if not header:
            return

        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            # Expect the same number of columns as fields defined above
            if len(parts) < 15:
                continue

            try:
                (
                    ts_str,
                    ip_src,
                    ip_dst,
                    ip_proto,
                    tcp_sport,
                    tcp_dport,
                    udp_sport,
                    udp_dport,
                    frame_len,
                    tcp_len,
                    syn_flag,
                    ack_flag,
                    rst_flag,
                    psh_flag,
                    urg_flag,
                ) = parts[:15]

                timestamp = float(ts_str) if ts_str else 0.0
                src_ip = ip_src or "0.0.0.0"
                dst_ip = ip_dst or "0.0.0.0"

                # Prefer TCP ports; fall back to UDP
                def _to_int(x: str) -> int:
                    try:
                        return int(x)
                    except ValueError:
                        return 0

                src_port = _to_int(tcp_sport or udp_sport)
                dst_port = _to_int(tcp_dport or udp_dport)
                protocol = ip_proto or "0"

                length = _to_int(frame_len)
                payload_length = _to_int(tcp_len)

                def _to_flag(x: str) -> int:
                    if not x:
                        return 0
                    try:
                        return int(x)
                    except ValueError:
                        return 0

                packet = Packet(
                    timestamp=timestamp,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=src_port,
                    dst_port=dst_port,
                    protocol=protocol,
                    length=length,
                    payload_length=payload_length,
                    tcp_syn=_to_flag(syn_flag),
                    tcp_ack=_to_flag(ack_flag),
                    tcp_rst=_to_flag(rst_flag),
                    tcp_psh=_to_flag(psh_flag),
                    tcp_urg=_to_flag(urg_flag),
                )

                yield packet

            except Exception:
                # Robust against parse issues; skip malformed lines
                continue

        # If we exit the loop, ensure the process is terminated
        try:
            proc.terminate()
        except Exception:
            pass
