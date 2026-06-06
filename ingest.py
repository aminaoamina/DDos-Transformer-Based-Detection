from incidents.common.ingest_common import parse_request_payload_common


def parse_request_payload(request):
    """Parse a Wazuh-style DDoS alert request.

    This mirrors the ingest behaviour of the other incident types and
    simply delegates to the common Wazuh JSON parsing helper.
    """

    return parse_request_payload_common(request)
