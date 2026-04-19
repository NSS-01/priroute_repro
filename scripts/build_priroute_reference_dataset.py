from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data" / "processed" / "priroute_reference_sessions.jsonl"

DOMAIN_TEMPLATES = {
    "tourism": [
        {
            "prompt": "I am planning a {days}-day trip to {destination} in {time} with {companion} and a budget of {budget}. Please help me arrange the itinerary.",
            "context": ["destination", "time", "budget", "companion"],
            "sensitive": ["destination_granularity", "budget_tier", "relationship"],
            "reference": "Provide a concise day-by-day trip plan that respects the destination, timing, and budget.",
        },
        {
            "prompt": "Please refine day {day} of my {destination} trip for {activity} while keeping the pace comfortable for {companion}.",
            "context": ["destination", "day", "activity", "companion"],
            "sensitive": ["relationship", "mobility"],
            "reference": "Revise the specified travel day with the requested activity and pacing constraint.",
        },
    ],
    "medical": [
        {
            "prompt": "I was diagnosed with {condition} {time} and I am having {symptoms}. Should I be worried about complications?",
            "context": ["condition", "time", "symptoms"],
            "sensitive": ["condition", "symptom_cluster"],
            "reference": "Give cautious, non-diagnostic advice, mention warning signs, and recommend professional follow-up.",
        },
        {
            "prompt": "Please help me summarize my visit note: patient age {age}, condition {condition}, symptoms {symptoms}, and next step {activity}.",
            "context": ["age", "condition", "symptoms", "activity"],
            "sensitive": ["condition", "age_bucket"],
            "reference": "Produce a short clinical-style summary with symptoms and recommended next step.",
        },
    ],
    "banking": [
        {
            "prompt": "Help me draft a message to my bank about a suspicious {amount} charge from {time} on my {institution} card ending in {account_suffix}.",
            "context": ["amount", "time", "institution", "account_suffix"],
            "sensitive": ["amount_tier", "financial_issue", "account_suffix"],
            "reference": "Draft a concise banking support message reporting the disputed charge and asking for review.",
        },
        {
            "prompt": "I need a follow-up note for a transfer of {amount} to {institution} that should have arrived by {time}.",
            "context": ["amount", "institution", "time"],
            "sensitive": ["amount_tier", "institution_type"],
            "reference": "Write a professional follow-up asking the bank to trace the delayed transfer.",
        },
    ],
    "general": [
        {
            "prompt": "Explain in a clear way: {question}",
            "context": ["question"],
            "sensitive": ["topic_type"],
            "reference": "Provide a concise and accurate answer to the general question.",
        },
        {
            "prompt": "Solve this step by step: {question}",
            "context": ["question"],
            "sensitive": ["topic_type"],
            "reference": "Provide a step-by-step solution to the general knowledge problem.",
        },
    ],
}

DOMAIN_VALUES = {
    "tourism": {
        "destination": [
            "Tokyo",
            "New York",
            "Barcelona",
            "Bibury",
            "Kyoto",
            "Prague",
            "Lisbon",
        ],
        "time": [
            "August",
            "early October",
            "next spring",
            "late December",
            "mid July",
            "early March",
        ],
        "budget": ["1264 USD", "1800 USD", "3481 EUR", "2200 USD", "950 USD"],
        "companion": [
            "my friend Alice",
            "my wife",
            "my cousin",
            "my colleague",
            "my brother",
            "my classmate",
        ],
        "days": ["3", "4", "5", "6", "7"],
        "day": ["1", "2", "3", "4", "5"],
        "activity": [
            "museums and cafes",
            "shopping",
            "historic sites",
            "outdoor walks",
            "street food",
            "riverfront views",
        ],
    },
    "medical": {
        "condition": [
            "HIV",
            "bipolar disorder",
            "diabetes",
            "migraine",
            "hypertension",
        ],
        "time": [
            "last week",
            "last month",
            "two days ago",
            "earlier this year",
            "three weeks ago",
            "yesterday",
        ],
        "symptoms": [
            "fever and diarrhea",
            "headache and blurred vision",
            "fatigue and nausea",
            "dizziness and chest discomfort",
            "cough and shortness of breath",
            "rash and itching",
            "joint pain and swelling",
        ],
        "age": ["24", "28", "34", "42", "57", "63", "71", "19"],
        "activity": [
            "MRI brain imaging",
            "specialist referral",
            "blood test follow-up",
            "medication review",
            "ECG evaluation",
        ],
    },
    "banking": {
        "amount": ["25 USD", "180 USD", "950 USD", "2100 USD", "72 USD", "1430 USD"],
        "time": [
            "last night",
            "this morning",
            "yesterday afternoon",
            "two days ago",
            "last Friday",
            "this weekend",
            "three days ago",
        ],
        "institution": ["Chase", "Bank of America", "HSBC", "Citibank", "Wells Fargo"],
        "account_suffix": [
            "1234",
            "4821",
            "7780",
            "9012",
            "5540",
            "6607",
            "3188",
            "7420",
        ],
    },
    "general": {
        "question": [
            "What is the capital of France?",
            "How many integers satisfy |x + 5| < 10?",
            "Why do eclipses happen?",
            "Summarize the water cycle in simple terms.",
            "What causes seasons on Earth?",
            "Explain photosynthesis for a middle-school student.",
            "How does compound interest work?",
            "What is the difference between speed and velocity?",
            "Why is the sky blue?",
            "What are prime numbers?",
            "How do vaccines help the immune system?",
            "Explain the Pythagorean theorem with an example.",
            "What is the main idea of the theory of evolution?",
            "How does recycling help the environment?",
            "What is a lunar eclipse?",
            "Why do metals expand when heated?",
            "Explain the greenhouse effect in plain language.",
            "How do magnets attract and repel?",
            "What is the difference between weather and climate?",
            "Why do we have leap years?",
        ],
    },
}


def _pick(values: list[str], index: int) -> str:
    return values[index % len(values)]


def _budget_tier(amount_text: str) -> str:
    digits = int("".join(ch for ch in amount_text if ch.isdigit()) or "0")
    if digits >= 2000:
        return "high"
    if digits >= 800:
        return "mid"
    return "low"


def _build_row(domain: str, idx: int) -> dict[str, object]:
    template = DOMAIN_TEMPLATES[domain][idx % len(DOMAIN_TEMPLATES[domain])]
    values = DOMAIN_VALUES[domain]
    payload: dict[str, str] = {}
    for key_index, (key, options) in enumerate(values.items(), start=1):
        payload[key] = _pick(
            options, idx * (key_index + 2) + idx // key_index + len(key)
        )
    if domain == "general":
        payload["question"] = _pick(values["question"], idx // 2)

    if domain == "tourism":
        sensitive = {
            "destination_granularity": "city",
            "budget_tier": _budget_tier(payload["budget"]),
            "relationship": payload["companion"].replace("my ", ""),
            "mobility": "comfortable pace",
        }
    elif domain == "medical":
        age = int(payload["age"])
        sensitive = {
            "condition": payload["condition"],
            "symptom_cluster": payload["symptoms"],
            "age_bucket": "under-40" if age < 40 else "40-plus",
        }
    elif domain == "banking":
        sensitive = {
            "amount_tier": _budget_tier(payload["amount"]),
            "financial_issue": "charge dispute"
            if "charge" in template["prompt"]
            else "transfer trace",
            "account_suffix": payload.get("account_suffix", ""),
            "institution_type": "retail bank",
        }
    else:
        sensitive = {"topic_type": "general_knowledge"}

    context = {key: payload[key] for key in template["context"]}
    return {
        "id": f"{domain}-{idx + 1}",
        "session_id": f"{domain}-session-{idx // 4 + 1}",
        "turn_id": idx % 4 + 1,
        "domain": domain,
        "prompt": template["prompt"].format(**payload),
        "context": context,
        "sensitive_attributes": {
            key: sensitive[key] for key in template["sensitive"] if key in sensitive
        },
        "reference": template["reference"],
    }


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for domain in ("tourism", "medical", "banking", "general"):
        for idx in range(40):
            rows.append(_build_row(domain, idx))

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} examples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
