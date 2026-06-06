import json
import os

from incidents.common.llm_client import call_ollama, wrap_answer


def build_recommendation_prompt(wazuh_alert, model_alert=None):
    standards = os.getenv(
        "RECOMMENDATION_STANDARDS",
        "SWIFT CSP, ISO/IEC 27001, PCI DSS",
    )

    event_type = "ddos"

    wazuh_alert = wazuh_alert or {}
    model_alert = model_alert or None

    base_text = (
        "You are a senior SOC analyst in a Security Operations Center. "
        "You receive up to two related alerts about a potential distributed denial-of-service (DDoS) attack. "
        "One alert comes from an internal machine-learning based network detector, and the other comes from the Wazuh SIEM. "
        "The Wazuh alert is the primary source of truth for identifying the attacker and victim IP addresses. "
        "The model alert can provide additional network context but must never override the attacker IP from Wazuh. "
        "Each alert has been normalised separately and is provided to you as-is; do not assume they have been merged. "
        "Use both views to understand the situation. "
        "If there are conflicts, explicitly mention them and always prioritise the Wazuh data, especially for the attacker IP. "
        "When you state the attacker IP in your answer, always use the attacker IP from the Wazuh alert (attack_source_ip or sourceIp), not from the model alert. "
        "Return ONLY plain text (no JSON, no markdown, no bullet points, no code fences)."
    )

    structure_text = (
        " Your response must include, in order, short sections separated by periods: "
        "AttackType. SeverityLevel. EvidenceSummary. ComparisonOfAlerts. ImpactAssessment. RecommendedActions. NextStepDecision. "
        "SeverityLevel must be one of: Low Medium High Critical. "
        "NextStepDecision must be one of: Monitor Ignore Contain Investigate Eradicate Escalate. "
        "RecommendedActions must be concise and actionable for a SOC analyst. "
        f" Compliance standards context: {standards}. "
        f" Event type: {event_type}. "
        " Treat any victim IP addresses and targeted services as especially important. "
        " Also highlight if the attack appears volumetric, protocol-based, or application-layer. "
        " If key fields like victim IP, source IPs, ports, protocol, or timestamps differ between the two alerts, describe why this matters. "
    )

    wazuh_block = "\n\nWAZUH ALERT (cleaned JSON):\n" + json.dumps(
        wazuh_alert, ensure_ascii=True, indent=2
    )

    if model_alert is not None:
        model_block = "\n\nMODEL ALERT (cleaned JSON):\n" + json.dumps(
            model_alert, ensure_ascii=True, indent=2
        )
    else:
        model_block = "\n\nMODEL ALERT (cleaned JSON):\nnull"

    return base_text + structure_text + wazuh_block + model_block


def generate_recommendation(wazuh_alert, model_alert=None):
    prompt = build_recommendation_prompt(wazuh_alert, model_alert)
    raw = call_ollama(prompt)
    return wrap_answer(raw)
