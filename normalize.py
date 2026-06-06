from typing import Any, Dict

from incidents.common.normalize_common import _dig, _fallback_summary, _prune_empty


def build_clean_wazuh_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a single Wazuh DDoS alert.

    This mirrors the style of the other Wazuh-based normalizers
    (login_failed, mimikatz): we expose high-level metadata and
    keep the original ``all_fields`` structure in a pruned form.
    """

    if not isinstance(payload, dict):
        payload = {}

    source_ip = _dig(payload, "all_fields", "data", "win", "eventdata", "sourceIp") or _dig(
        payload, "text", "win", "eventdata", "sourceIp"
    )
    destination_ip = _dig(
        payload, "all_fields", "data", "win", "eventdata", "destinationIp"
    ) or _dig(payload, "text", "win", "eventdata", "destinationIp")

    cleaned: Dict[str, Any] = {
        "event_type": "ddos",
        "source": "wazuh",
        "severity": payload.get("severity"),
        "pretext": payload.get("pretext"),
        "title": payload.get("title"),
        "text": payload.get("text"),
        "rule_id": payload.get("rule_id") or _dig(payload, "all_fields", "rule", "id"),
        "timestamp": payload.get("timestamp") or _dig(payload, "all_fields", "timestamp"),
        "id": payload.get("id"),
        # For analyst clarity we promote attacker/victim IPs to top level
        # while still keeping the detailed structure under all_fields.
        "attack_source_ip": source_ip,
        "victim_ip": destination_ip,
        "all_fields": {
            "timestamp": _dig(payload, "all_fields", "timestamp"),
            "rule": {
                "level": _dig(payload, "all_fields", "rule", "level"),
                "description": _dig(payload, "all_fields", "rule", "description"),
                "id": _dig(payload, "all_fields", "rule", "id"),
                "mitre": {
                    "id": _dig(payload, "all_fields", "rule", "mitre", "id"),
                    "tactic": _dig(payload, "all_fields", "rule", "mitre", "tactic"),
                    "technique": _dig(payload, "all_fields", "rule", "mitre", "technique"),
                },
                "firedtimes": _dig(payload, "all_fields", "rule", "firedtimes"),
                "groups": _dig(payload, "all_fields", "rule", "groups"),
            },
            "agent": {
                "id": _dig(payload, "all_fields", "agent", "id"),
                "name": _dig(payload, "all_fields", "agent", "name"),
                "ip": _dig(payload, "all_fields", "agent", "ip"),
            },
            "manager": {
                "name": _dig(payload, "all_fields", "manager", "name"),
            },
            "decoder": {
                "name": _dig(payload, "all_fields", "decoder", "name"),
            },
            "data": {
                "win": {
                    "system": {
                        "providerName": _dig(
                            payload, "all_fields", "data", "win", "system", "providerName"
                        )
                        or _dig(payload, "text", "win", "system", "providerName"),
                        "eventID": _dig(
                            payload, "all_fields", "data", "win", "system", "eventID"
                        )
                        or _dig(payload, "text", "win", "system", "eventID"),
                        "systemTime": _dig(
                            payload, "all_fields", "data", "win", "system", "systemTime"
                        )
                        or _dig(payload, "text", "win", "system", "systemTime"),
                        "computer": _dig(
                            payload, "all_fields", "data", "win", "system", "computer"
                        )
                        or _dig(payload, "text", "win", "system", "computer"),
                        "severityValue": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "system",
                            "severityValue",
                        )
                        or _dig(payload, "text", "win", "system", "severityValue"),
                        "message": _dig(
                            payload, "all_fields", "data", "win", "system", "message"
                        )
                        or _dig(payload, "text", "win", "system", "message"),
                    },
                    "eventdata": {
                        "utcTime": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "utcTime"
                        )
                        or _dig(payload, "text", "win", "eventdata", "utcTime"),
                        "processGuid": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "processGuid"
                        )
                        or _dig(payload, "text", "win", "eventdata", "processGuid"),
                        "processId": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "processId"
                        )
                        or _dig(payload, "text", "win", "eventdata", "processId"),
                        "image": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "image"
                        )
                        or _dig(payload, "text", "win", "eventdata", "image"),
                        "user": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "user"
                        )
                        or _dig(payload, "text", "win", "eventdata", "user"),
                        "protocol": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "protocol"
                        )
                        or _dig(payload, "text", "win", "eventdata", "protocol"),
                        "initiated": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "initiated"
                        )
                        or _dig(payload, "text", "win", "eventdata", "initiated"),
                        "sourceIsIpv6": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "sourceIsIpv6",
                        )
                        or _dig(payload, "text", "win", "eventdata", "sourceIsIpv6"),
                        "sourceIp": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "sourceIp"
                        )
                        or _dig(payload, "text", "win", "eventdata", "sourceIp"),
                        "sourcePort": _dig(
                            payload, "all_fields", "data", "win", "eventdata", "sourcePort"
                        )
                        or _dig(payload, "text", "win", "eventdata", "sourcePort"),
                        "destinationIsIpv6": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "destinationIsIpv6",
                        )
                        or _dig(payload, "text", "win", "eventdata", "destinationIsIpv6"),
                        "destinationIp": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "destinationIp",
                        )
                        or _dig(payload, "text", "win", "eventdata", "destinationIp"),
                        "destinationHostname": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "destinationHostname",
                        )
                        or _dig(payload, "text", "win", "eventdata", "destinationHostname"),
                        "destinationPort": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "destinationPort",
                        )
                        or _dig(payload, "text", "win", "eventdata", "destinationPort"),
                        "destinationPortName": _dig(
                            payload,
                            "all_fields",
                            "data",
                            "win",
                            "eventdata",
                            "destinationPortName",
                        )
                        or _dig(payload, "text", "win", "eventdata", "destinationPortName"),
                    },
                }
            },
            "location": _dig(payload, "all_fields", "location"),
        },
    }

    cleaned = _prune_empty(cleaned)
    if cleaned:
        return cleaned

    return _fallback_summary(payload, "No known fields matched the ddos Wazuh normalization map.")


def build_clean_model_payload(model_alert: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a single alert coming from the realtime DDoS model.

    The incoming shape is defined in ``realtime_ddos_detector.py`` and
    already fairly structured; here we just standardise field names and
    prune empty values.
    """

    if not isinstance(model_alert, dict):
        model_alert = {}

    cleaned: Dict[str, Any] = {
        "event_type": "ddos",
        "source": "realtime_model",
        "timestamp": model_alert.get("timestamp"),
        "flow_id": model_alert.get("flow_id"),
        "attack_probability": model_alert.get("attack_probability"),
        "anomaly_score": model_alert.get("anomaly_score"),
        "attack_source_ip": model_alert.get("attack_source_ip"),
        "victim_ip": model_alert.get("victim_ip"),
        "protocol": {
            "name": _dig(model_alert, "protocol", "name"),
            "number": _dig(model_alert, "protocol", "number"),
        },
        "flow": {
            "src_ip": _dig(model_alert, "flow", "src_ip"),
            "src_port": _dig(model_alert, "flow", "src_port"),
            "dst_ip": _dig(model_alert, "flow", "dst_ip"),
            "dst_port": _dig(model_alert, "flow", "dst_port"),
        },
        "stats": {
            "total_packets": _dig(model_alert, "stats", "total_packets"),
            "total_bytes": _dig(model_alert, "stats", "total_bytes"),
            "duration_seconds": _dig(model_alert, "stats", "duration_seconds"),
        },
    }

    cleaned = _prune_empty(cleaned)
    if cleaned:
        return cleaned

    return _fallback_summary(model_alert, "No known fields matched the ddos model alert normalization map.")


def build_clean_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Backwards-compatible entry point used for Wazuh DDoS alerts.

    Other code paths in the app import this as the DDoS normalizer,
    so we keep the name but restrict it to *one* alert at a time.
    """

    return build_clean_wazuh_payload(payload)
