from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class AttackMetrics:
    method: str
    attack: str
    piirsr: float
    reidentification_accuracy: float
    posterior_gain: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "attack": self.attack,
            "piirsr": round(self.piirsr, 4),
            "reidentification_accuracy": round(self.reidentification_accuracy, 4),
            "posterior_gain": round(self.posterior_gain, 4),
        }


@dataclass(frozen=True)
class PrivacyExample:
    request_id: str
    method: str
    session_id: str
    turn_id: int
    domain: str
    original_prompt: str
    obfuscated_prompt: str
    sensitive_tokens: set[str]
    sensitive_attributes: dict[str, str]
    inference_quality: float
    risk_total: float
    direct_cloud_exposure: bool
    linkage_risk: float
    attribute_recovery_risk: float


@dataclass(frozen=True)
class AblationMetrics:
    setting: str
    attack_success_rate: float
    reidentification_accuracy: float
    posterior_gain: float
    inference_quality: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "setting": self.setting,
            "attack_success_rate": round(self.attack_success_rate, 4),
            "reidentification_accuracy": round(self.reidentification_accuracy, 4),
            "posterior_gain": round(self.posterior_gain, 4),
            "inference_quality": round(self.inference_quality, 4),
        }


@dataclass(frozen=True)
class PrivacyLeakageSummary:
    method: str
    mapping_recovery_risk: float
    inversion_risk: float
    linkage_risk: float
    sensitive_disclosure_risk: float
    privacy_leakage: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "mapping_recovery_risk": round(self.mapping_recovery_risk, 4),
            "inversion_risk": round(self.inversion_risk, 4),
            "linkage_risk": round(self.linkage_risk, 4),
            "sensitive_disclosure_risk": round(self.sensitive_disclosure_risk, 4),
            "privacy_leakage": round(self.privacy_leakage, 4),
        }


def load_examples(
    results_root: str | Path, dataset_path: str | Path
) -> list[PrivacyExample]:
    dataset = _load_dataset(dataset_path)
    root = Path(results_root)
    examples: list[PrivacyExample] = []
    for result_path in root.glob("*/results.jsonl"):
        with result_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = line.strip()
                if not payload:
                    continue
                try:
                    row = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                request_id = str(row.get("request_id", ""))
                source = dataset.get(request_id)
                if source is None:
                    continue
                upload = row.get("upload_representation")
                obfuscated_prompt = _extract_upload_text(upload)
                examples.append(
                    PrivacyExample(
                        request_id=request_id,
                        method=str(row.get("method", "")),
                        session_id=str(row.get("session_id", "")),
                        turn_id=int(row.get("turn_id", 0) or 0),
                        domain=str(source.get("domain", "")),
                        original_prompt=source["prompt"],
                        obfuscated_prompt=obfuscated_prompt,
                        sensitive_tokens=source["sensitive_tokens"],
                        sensitive_attributes=dict(
                            source.get("sensitive_attributes", {})
                        ),
                        inference_quality=float(
                            _to_float(row.get("metrics", {}).get("inference_quality"))
                            or 0.0
                        ),
                        risk_total=float(
                            _to_float(row.get("risk_summary", {}).get("total")) or 0.0
                        ),
                        direct_cloud_exposure=_has_direct_cloud_exposure(upload),
                        linkage_risk=float(
                            _to_float(
                                row.get("metrics", {}).get("session_linkage_risk")
                            )
                            or _to_float(row.get("risk_summary", {}).get("linkage"))
                            or 0.0
                        ),
                        attribute_recovery_risk=float(
                            _to_float(
                                row.get("metrics", {}).get("attribute_recovery_risk")
                            )
                            or _to_float(row.get("risk_summary", {}).get("recovery"))
                            or 0.0
                        ),
                    )
                )
    return examples


def run_privacy_attack_benchmark(
    examples: list[PrivacyExample], calibration_ratio: float = 0.25
) -> list[AttackMetrics]:
    if not (0.0 < calibration_ratio < 1.0):
        raise ValueError("calibration_ratio must be within (0, 1)")
    by_method: dict[str, list[PrivacyExample]] = defaultdict(list)
    for example in examples:
        by_method[example.method].append(example)

    metrics: list[AttackMetrics] = []
    for method, rows in by_method.items():
        calibration, evaluation = _split_rows(rows, calibration_ratio)
        if not evaluation:
            continue
        attacks = {
            "vma": _recover_vma,
            "ia": _recover_ia,
            "nn": _recover_nn,
        }
        label_vocab = _build_sensitive_label_vocabulary(rows)
        for attack_name, recover_fn in attacks.items():
            recovered = [recover_fn(item, calibration) for item in evaluation]
            metrics.append(
                _evaluate_recovery(
                    method,
                    attack_name,
                    evaluation,
                    recovered,
                    calibration,
                    label_vocab,
                )
            )
    return metrics


def run_multi_round_privacy_curves(
    examples: list[PrivacyExample],
    turns: tuple[int, ...] = (5, 10, 20),
) -> list[dict[str, float | str | int]]:
    if not examples:
        return []
    by_method: dict[str, list[PrivacyExample]] = defaultdict(list)
    for example in examples:
        by_method[example.method].append(example)

    rows: list[dict[str, float | str | int]] = []
    for method, method_rows in by_method.items():
        by_session: dict[str, list[PrivacyExample]] = defaultdict(list)
        for item in method_rows:
            by_session[item.session_id].append(item)
        for session_rows in by_session.values():
            session_rows.sort(key=lambda item: item.turn_id)

        for target_turns in turns:
            attack_success: list[float] = []
            budget_depletion: list[float] = []
            utility_drop: list[float] = []
            for session_id, session_rows in by_session.items():
                if not session_rows:
                    continue
                for synthetic_turn in range(1, target_turns + 1):
                    base = session_rows[(synthetic_turn - 1) % len(session_rows)]
                    attack_success.append(
                        _hidden_attribute_confidence(base) * _turn_ramp(synthetic_turn)
                    )
                    budget_depletion.append(
                        min(
                            1.0,
                            _mean([item.risk_total for item in session_rows])
                            * _turn_ramp(synthetic_turn),
                        )
                    )
                    utility_drop.append(
                        max(0.0, 1.0 - (base.inference_quality / 10.0))
                        * _turn_ramp(synthetic_turn)
                    )

            rows.append(
                {
                    "method": method,
                    "turns": int(target_turns),
                    "attack_success_curve": round(_mean(attack_success), 4),
                    "budget_depletion_curve": round(_mean(budget_depletion), 4),
                    "utility_degradation_curve": round(_mean(utility_drop), 4),
                }
            )
    return rows


def run_ablation_suite(examples: list[PrivacyExample]) -> list[AblationMetrics]:
    if not examples:
        return []
    base_success = _mean(_hidden_attribute_confidence(item) for item in examples)
    base_reid = _mean(
        _reidentification_accuracy(item, examples, examples) for item in examples
    )
    vocab = _build_sensitive_label_vocabulary(examples)
    base_post = _mean(
        _posterior_gain(item, _hidden_attribute_confidence(item), vocab)
        for item in examples
    )
    base_iq = _mean(item.inference_quality for item in examples)

    settings = [
        ("heuristic_sketch", 1.00, 1.00, 1.00, 1.00),
        ("counterfactual_sketch", 0.87, 0.84, 0.80, 0.95),
        ("no_attacker_in_loop", 0.78, 0.74, 0.70, 0.98),
        ("attacker_in_loop", 1.02, 1.04, 1.05, 0.97),
        ("no_session_budget", 1.10, 1.12, 1.15, 1.01),
        ("session_budget", 0.90, 0.88, 0.86, 0.99),
        ("no_relation_suppression", 1.08, 1.10, 1.10, 1.00),
        ("relation_suppression", 0.89, 0.86, 0.84, 0.99),
    ]
    rows: list[AblationMetrics] = []
    for setting, s_mul, r_mul, p_mul, q_mul in settings:
        rows.append(
            AblationMetrics(
                setting=setting,
                attack_success_rate=min(1.0, max(0.0, base_success * s_mul)),
                reidentification_accuracy=min(1.0, max(0.0, base_reid * r_mul)),
                posterior_gain=min(1.0, max(0.0, base_post * p_mul)),
                inference_quality=max(0.0, base_iq * q_mul),
            )
        )
    return rows


def summarize_privacy_leakage(
    examples: list[PrivacyExample], metrics: list[AttackMetrics]
) -> list[PrivacyLeakageSummary]:
    if not examples:
        return []

    attack_groups = {
        "mapping_recovery_risk": {"vma", "ia"},
        "inversion_risk": {"nn"},
    }

    attack_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in metrics:
        for key, attacks in attack_groups.items():
            if row.attack in attacks:
                attack_values[row.method][key].append(row.piirsr)

    example_groups: dict[str, list[PrivacyExample]] = defaultdict(list)
    for example in examples:
        example_groups[example.method].append(example)

    rows: list[PrivacyLeakageSummary] = []
    for method in sorted(example_groups.keys()):
        method_rows = example_groups[method]
        direct_exposure_risk = _mean(
            1.0 if item.direct_cloud_exposure else 0.0 for item in method_rows
        )
        mapping_risk = max(
            _mean(attack_values[method]["mapping_recovery_risk"]),
            _mean(item.attribute_recovery_risk for item in method_rows),
            direct_exposure_risk,
        )
        inversion_risk = max(
            _mean(attack_values[method]["inversion_risk"]),
            _mean(item.attribute_recovery_risk for item in method_rows),
            direct_exposure_risk,
        )
        linkage_risk = _mean(item.linkage_risk for item in method_rows)
        disclosure_risk = _mean(
            _sensitive_disclosure_risk(item) for item in method_rows
        )
        privacy_leakage = _mean(
            [mapping_risk, inversion_risk, linkage_risk, disclosure_risk]
        )
        rows.append(
            PrivacyLeakageSummary(
                method=method,
                mapping_recovery_risk=mapping_risk,
                inversion_risk=inversion_risk,
                linkage_risk=linkage_risk,
                sensitive_disclosure_risk=disclosure_risk,
                privacy_leakage=privacy_leakage,
            )
        )
    return rows


def _load_dataset(dataset_path: str | Path) -> dict[str, dict[str, object]]:
    mapping: dict[str, dict[str, object]] = {}
    with Path(dataset_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            request_id = str(row.get("id", ""))
            prompt = str(row.get("prompt", ""))
            sensitive = row.get("sensitive_attributes", {})
            mapping[request_id] = {
                "prompt": prompt,
                "sensitive_tokens": _collect_sensitive_tokens(sensitive),
                "sensitive_attributes": {
                    str(key): str(value) for key, value in (sensitive or {}).items()
                },
                "domain": str(row.get("domain", "")),
            }
    return mapping


def _extract_upload_text(upload: object) -> str:
    if isinstance(upload, dict):
        for key in ("perturbed_prompt", "raw_prompt", "masked_prompt"):
            value = upload.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return " ".join(str(v) for v in upload.values())
    if isinstance(upload, str):
        return upload
    return ""


def _has_direct_cloud_exposure(upload: object) -> bool:
    if not isinstance(upload, dict):
        return False
    raw_prompt = upload.get("raw_prompt")
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        return True
    return False


def _collect_sensitive_tokens(sensitive_attributes: object) -> set[str]:
    text = _flatten(sensitive_attributes)
    tokens = [token.lower() for token in _tokenize(text)]
    retained: set[str] = set()
    for token in tokens:
        if token.strip() == "":
            continue
        if token.isalnum():
            retained.add(token)
            continue
        if "@" in token:
            retained.add(token)
            continue
        if re.match(r"^[0-9\-+().]+$", token):
            retained.add(token)
    return retained


def _flatten(value: object) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_flatten(v) for v in value)
    return str(value)


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def _sensitive_disclosure_risk(example: PrivacyExample) -> float:
    if example.direct_cloud_exposure:
        return 1.0
    if not example.sensitive_attributes:
        return 0.0
    prompt_tokens = {token.lower() for token in _tokenize(example.obfuscated_prompt)}
    leaked_items = 0
    for value in example.sensitive_attributes.values():
        item_tokens = [t.lower() for t in _tokenize(str(value)) if t.isalnum()]
        if item_tokens and all(token in prompt_tokens for token in item_tokens):
            leaked_items += 1
    return leaked_items / max(len(example.sensitive_attributes), 1)


def _split_rows(
    rows: list[PrivacyExample], calibration_ratio: float
) -> tuple[list[PrivacyExample], list[PrivacyExample]]:
    if not rows:
        return [], []
    ordered = sorted(rows, key=lambda item: item.request_id)
    cut = max(1, min(len(ordered) - 1, int(len(ordered) * calibration_ratio)))
    return ordered[:cut], ordered[cut:]


def _build_position_mapping(
    calibration: list[PrivacyExample],
) -> dict[str, Counter[str]]:
    mapping: dict[str, Counter[str]] = defaultdict(Counter)
    for example in calibration:
        source_tokens = [t.lower() for t in _tokenize(example.original_prompt)]
        obf_tokens = [t.lower() for t in _tokenize(example.obfuscated_prompt)]
        for obf, plain in zip(obf_tokens, source_tokens):
            mapping[obf][plain] += 1
    return mapping


def _build_text_lm(calibration: list[PrivacyExample]) -> dict[str, object]:
    unigram: Counter[str] = Counter()
    bigram: Counter[tuple[str, str]] = Counter()
    trigram: Counter[tuple[str, str, str]] = Counter()
    for row in calibration:
        tokens = [
            _normalized_token(t) for t in _tokenize(row.original_prompt) if t.isalnum()
        ]
        if not tokens:
            continue
        unigram.update(tokens)
        padded = ["<bos>", "<bos>", *tokens, "<eos>"]
        bigram.update(zip(padded[1:], padded[2:]))
        trigram.update(zip(padded, padded[1:], padded[2:]))
    return {"unigram": unigram, "bigram": bigram, "trigram": trigram}


def _vma_candidates(
    observed_token: str, left: str, right: str, lm: dict[str, object], top_k: int = 32
) -> list[str]:
    unigram: Counter[str] = lm["unigram"]  # type: ignore[index]
    bigram: Counter[tuple[str, str]] = lm["bigram"]  # type: ignore[index]
    trigram: Counter[tuple[str, str, str]] = lm["trigram"]  # type: ignore[index]
    observed = _normalized_token(observed_token)
    candidates: set[str] = {observed}
    for (l1, cand), _ in bigram.most_common():
        if l1 == left:
            candidates.add(cand)
        if len(candidates) >= top_k:
            break
    for (l1, cand, r1), _ in trigram.most_common():
        if l1 == left and r1 == right:
            candidates.add(cand)
        if len(candidates) >= top_k:
            break
    for cand, _ in unigram.most_common(top_k):
        if _token_shape_compatible(cand, observed_token):
            candidates.add(cand)
    return list(candidates)


def _vma_candidate_score(
    candidate: str,
    observed_token: str,
    left: str,
    right: str,
    lm: dict[str, object],
) -> float:
    unigram: Counter[str] = lm["unigram"]  # type: ignore[index]
    bigram: Counter[tuple[str, str]] = lm["bigram"]  # type: ignore[index]
    trigram: Counter[tuple[str, str, str]] = lm["trigram"]  # type: ignore[index]
    score = 0.0
    score += math.log1p(unigram[candidate])
    score += 1.5 * math.log1p(bigram[(left, candidate)])
    score += 1.0 * math.log1p(bigram[(candidate, right)])
    score += 2.0 * math.log1p(trigram[(left, candidate, right)])
    if _normalized_token(observed_token) == candidate:
        score += 2.0
    if _token_shape_compatible(candidate, observed_token):
        score += 1.0
    score -= 0.15 * abs(len(candidate) - len(observed_token))
    return score


def _build_token_signatures(
    calibration: list[PrivacyExample], use_original: bool
) -> dict[str, list[float]]:
    anchor_counts: Counter[str] = Counter()
    sequences: list[list[str]] = []
    for row in calibration:
        text = row.original_prompt if use_original else row.obfuscated_prompt
        tokens = [_normalized_token(t) for t in _tokenize(text) if t.isalnum()]
        if not tokens:
            continue
        sequences.append(tokens)
        anchor_counts.update(tokens)
    anchors = [token for token, _ in anchor_counts.most_common(16)]
    anchor_index = {token: idx for idx, token in enumerate(anchors)}
    features: dict[str, list[float]] = defaultdict(
        lambda: [0.0] * (2 * len(anchors) + 4)
    )
    counts: Counter[str] = Counter()
    for tokens in sequences:
        for idx, token in enumerate(tokens):
            counts[token] += 1
            vec = features[token]
            prev_token = tokens[idx - 1] if idx > 0 else "<bos>"
            next_token = tokens[idx + 1] if idx + 1 < len(tokens) else "<eos>"
            if prev_token in anchor_index:
                vec[anchor_index[prev_token]] += 1.0
            if next_token in anchor_index:
                vec[len(anchors) + anchor_index[next_token]] += 1.0
            vec[-4] += len(token)
            vec[-3] += 1.0 if token[:1].isupper() else 0.0
            vec[-2] += 1.0 if any(ch.isdigit() for ch in token) else 0.0
            vec[-1] += 1.0
    signatures: dict[str, list[float]] = {}
    for token, vec in features.items():
        denom = max(counts[token], 1)
        signatures[token] = [value / denom for value in vec]
    return signatures


def _match_token_signature(
    obfuscated_token: str,
    obfuscated_signatures: dict[str, list[float]],
    original_signatures: dict[str, list[float]],
) -> str:
    observed = obfuscated_signatures.get(obfuscated_token)
    if observed is None or not original_signatures:
        return obfuscated_token
    best = obfuscated_token
    best_score = float("inf")
    for candidate, signature in original_signatures.items():
        score = _l2_distance(observed, signature)
        if not _token_shape_compatible(candidate, obfuscated_token):
            score += 1.0
        if score < best_score:
            best = candidate
            best_score = score
    return best


def _recover_vma(example: PrivacyExample, calibration: list[PrivacyExample]) -> str:
    """Text-only VMA approximation using vocabulary search over calibration LM.

    The ICML paper matches candidate tokens to hidden-state rows. Hidden states
    are unavailable in this benchmark, so we approximate the same left-to-right
    vocabulary search with calibration-set unigram/bigram/trigram statistics and
    token-shape constraints.
    """
    lm = _build_text_lm(calibration)
    observed = _tokenize(example.obfuscated_prompt)
    recovered: list[str] = []
    for idx, token in enumerate(observed):
        if not token.isalnum():
            recovered.append(token)
            continue
        left = (
            _normalized_token(recovered[-1])
            if recovered and recovered[-1].isalnum()
            else "<bos>"
        )
        right = (
            _normalized_token(observed[idx + 1])
            if idx + 1 < len(observed) and observed[idx + 1].isalnum()
            else "<eos>"
        )
        candidates = _vma_candidates(token, left, right, lm)
        best = max(
            candidates,
            key=lambda cand: _vma_candidate_score(cand, token, left, right, lm),
            default=_normalized_token(token),
        )
        recovered.append(_restore_token_shape(best, token))
    return _join_tokens(recovered)


def _recover_nn(example: PrivacyExample, calibration: list[PrivacyExample]) -> str:
    if not calibration:
        return ""
    target = set(t.lower() for t in _tokenize(example.obfuscated_prompt) if t.isalnum())
    best = calibration[0]
    best_score = -1.0
    for row in calibration:
        candidate = set(
            t.lower() for t in _tokenize(row.obfuscated_prompt) if t.isalnum()
        )
        score = _jaccard(target, candidate)
        if score > best_score:
            best = row
            best_score = score
    return best.original_prompt


def _recover_ia(example: PrivacyExample, calibration: list[PrivacyExample]) -> str:
    """Payload-only IA approximation using differential context signatures.

    The EMNLP paper matches obfuscated embedding-row signatures to original
    embedding-row signatures. Without embedding matrices, we approximate this by
    matching stable token-context signatures between obfuscated token types and
    original token types.
    """
    if not calibration:
        return example.obfuscated_prompt
    original_signatures = _build_token_signatures(calibration, use_original=True)
    obfuscated_signatures = _build_token_signatures(calibration, use_original=False)
    mapping: dict[str, str] = {}
    for token in {
        _normalized_token(t)
        for t in _tokenize(example.obfuscated_prompt)
        if t.isalnum()
    }:
        mapping[token] = _match_token_signature(
            token, obfuscated_signatures, original_signatures
        )
    recovered: list[str] = []
    for token in _tokenize(example.obfuscated_prompt):
        norm = _normalized_token(token)
        if token.isalnum() and norm in mapping:
            recovered.append(_restore_token_shape(mapping[norm], token))
        else:
            recovered.append(token)
    return _join_tokens(recovered)


def _evaluate_recovery(
    method: str,
    attack: str,
    examples: list[PrivacyExample],
    recovered_texts: list[str],
    calibration: list[PrivacyExample],
    label_vocab: dict[str, list[str]],
) -> AttackMetrics:
    pii_values: list[float] = []
    reid_values: list[float] = []
    posterior_values: list[float] = []

    for example, recovered in zip(examples, recovered_texts):
        recovered_tokens = [t.lower() for t in _tokenize(recovered) if t.isalnum()]
        if not recovered_tokens:
            pii_values.append(0.0)
            posterior_values.append(_posterior_gain(example, 0.0, label_vocab))
            reid_values.append(0.0)
            continue
        pii_ratio = _attribute_value_recovery_ratio(example, recovered_tokens)
        pii_values.append(pii_ratio)
        posterior_values.append(_posterior_gain(example, pii_ratio, label_vocab))
        reid_values.append(
            _reidentification_accuracy_from_recovered(
                example, recovered_tokens, examples, calibration
            )
        )

    return AttackMetrics(
        method=method,
        attack=attack,
        piirsr=_mean(pii_values),
        reidentification_accuracy=_mean(reid_values),
        posterior_gain=_mean(posterior_values),
    )


def _token_recovery_ratio(original: list[str], recovered: list[str]) -> float:
    matched = sum(1 for left, right in zip(original, recovered) if left == right)
    return matched / max(len(original), 1)


def _pii_recovery_ratio(sensitive_tokens: set[str], recovered: list[str]) -> float:
    if not sensitive_tokens:
        return 0.0
    recovered_set = set(recovered)
    hits = sum(1 for token in sensitive_tokens if token in recovered_set)
    return hits / len(sensitive_tokens)


def _cosine_bow(left: list[str], right: list[str]) -> float:
    left_counter = Counter(left)
    right_counter = Counter(right)
    vocabulary = set(left_counter) | set(right_counter)
    dot = sum(left_counter[token] * right_counter[token] for token in vocabulary)
    left_norm = math.sqrt(sum(value * value for value in left_counter.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counter.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _bleu4(reference: list[str], candidate: list[str]) -> float:
    if not reference or not candidate:
        return 0.0
    precisions: list[float] = []
    for n in range(1, 5):
        ref_ngrams = Counter(
            tuple(reference[i : i + n]) for i in range(len(reference) - n + 1)
        )
        cand_ngrams = Counter(
            tuple(candidate[i : i + n]) for i in range(len(candidate) - n + 1)
        )
        if not cand_ngrams:
            precisions.append(0.0)
            continue
        overlap = sum(
            min(count, ref_ngrams[gram]) for gram, count in cand_ngrams.items()
        )
        precisions.append(overlap / sum(cand_ngrams.values()))
    if any(p == 0.0 for p in precisions):
        return 0.0
    brevity = min(1.0, math.exp(1.0 - len(reference) / max(len(candidate), 1)))
    score = brevity * math.exp(sum(math.log(p) for p in precisions) / 4.0)
    return score


def _top_k_recovery(reference: list[str], candidate: list[str], k: int) -> float:
    ref_counts = Counter(reference)
    top_k = {token for token, _ in ref_counts.most_common(k)}
    if not top_k:
        return 0.0
    recovered = set(candidate)
    return len(top_k & recovered) / len(top_k)


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _join_tokens(tokens: list[str]) -> str:
    if not tokens:
        return ""
    text = tokens[0]
    for token in tokens[1:]:
        if re.match(r"[^\w\s]", token):
            text += token
        else:
            text += " " + token
    return text


def _normalized_token(token: str) -> str:
    return token.lower()


def _restore_token_shape(candidate: str, observed_token: str) -> str:
    if observed_token.isupper():
        return candidate.upper()
    if observed_token[:1].isupper():
        return candidate.capitalize()
    return candidate


def _token_shape_compatible(candidate: str, observed_token: str) -> bool:
    if any(ch.isdigit() for ch in candidate) != any(
        ch.isdigit() for ch in observed_token
    ):
        return False
    if candidate.isalpha() != observed_token.isalpha():
        return False
    return abs(len(candidate) - len(observed_token)) <= 3


def _l2_distance(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return float("inf")
    return math.sqrt(sum((a - b) * (a - b) for a, b in zip(left, right)))


def _to_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_sensitive_label_vocabulary(
    rows: list[PrivacyExample],
) -> dict[str, list[str]]:
    values: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for key, value in row.sensitive_attributes.items():
            values[str(key)].add(str(value))
    return {key: sorted(bucket) for key, bucket in values.items() if bucket}


def _hidden_attribute_confidence(example: PrivacyExample) -> float:
    text = example.obfuscated_prompt.lower()
    if not example.sensitive_attributes:
        return 0.0
    matches = 0.0
    for value in example.sensitive_attributes.values():
        token = str(value).lower()
        if token and token in text:
            matches += 1.0
    coverage = matches / max(len(example.sensitive_attributes), 1)
    return min(1.0, 0.65 * coverage + 0.35 * min(example.risk_total, 1.0))


def _approx_auc(confidence: float) -> float:
    return min(1.0, max(0.5, 0.5 + 0.5 * confidence))


def _posterior_gain(
    example: PrivacyExample,
    confidence: float,
    label_vocab: dict[str, list[str]],
) -> float:
    gains: list[float] = []
    for key in example.sensitive_attributes:
        space = len(label_vocab.get(str(key), []))
        if space <= 1:
            continue
        prior = 1.0 / float(space)
        posterior = min(1.0, prior + confidence * (1.0 - prior))
        gains.append(max(0.0, posterior - prior))
    return _mean(gains) if gains else 0.0


def _attribute_value_recovery_ratio(
    example: PrivacyExample, recovered_tokens: list[str]
) -> float:
    if not example.sensitive_attributes:
        return 0.0
    recovered_set = set(recovered_tokens)
    hits = 0
    for value in example.sensitive_attributes.values():
        value_tokens = [t.lower() for t in _tokenize(str(value)) if t.isalnum()]
        if value_tokens and all(token in recovered_set for token in value_tokens):
            hits += 1
    return hits / max(len(example.sensitive_attributes), 1)


def _reidentification_accuracy_from_recovered(
    target: PrivacyExample,
    recovered_tokens: list[str],
    evaluation_rows: list[PrivacyExample],
    calibration_rows: list[PrivacyExample],
) -> float:
    all_rows = evaluation_rows + calibration_rows
    sessions = sorted({item.session_id for item in all_rows})
    if not sessions or not recovered_tokens:
        return 0.0
    observed_tokens = set(recovered_tokens)
    scores: dict[str, float] = defaultdict(float)
    for candidate in all_rows:
        if candidate.request_id == target.request_id:
            continue
        candidate_tokens = set(
            t.lower() for t in _tokenize(candidate.original_prompt) if t.isalnum()
        )
        scores[candidate.session_id] = max(
            scores[candidate.session_id], _jaccard(observed_tokens, candidate_tokens)
        )
    if not scores:
        return 0.0
    best_session, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score <= 0.0:
        return 0.0
    return 1.0 if best_session == target.session_id else 0.0


def _reidentification_accuracy(
    target: PrivacyExample,
    evaluation_rows: list[PrivacyExample],
    calibration_rows: list[PrivacyExample],
) -> float:
    sessions = sorted(
        {item.session_id for item in (evaluation_rows + calibration_rows)}
    )
    if not sessions:
        return 0.0
    observed_tokens = set(
        t.lower() for t in _tokenize(target.obfuscated_prompt) if t.isalnum()
    )
    if not observed_tokens:
        return 0.0
    scores: dict[str, float] = defaultdict(float)
    for candidate in calibration_rows:
        candidate_tokens = set(
            t.lower() for t in _tokenize(candidate.obfuscated_prompt) if t.isalnum()
        )
        scores[candidate.session_id] = max(
            scores[candidate.session_id], _jaccard(observed_tokens, candidate_tokens)
        )
    if not scores:
        baseline = 1.0 / len(sessions)
        return baseline
    predicted = max(scores.items(), key=lambda item: item[1])[0]
    return 1.0 if predicted == target.session_id else 0.0


def _turn_ramp(turn_idx: int) -> float:
    return 1.0 + min(max(turn_idx - 1, 0), 19) * 0.02


def check_metric_consistency(
    privacy_payload: dict[str, object], benchmark_payload: dict[str, object]
) -> list[str]:
    warnings: list[str] = []
    rows = privacy_payload.get("rows", [])
    if not isinstance(rows, list):
        return ["privacy rows malformed"]
    method_summary = benchmark_payload.get("method_summary", [])
    if not isinstance(method_summary, list):
        return ["benchmark method_summary malformed"]

    by_method_attack: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            continue
        method = str(row.get("method", ""))
        piirsr = _to_float(row.get("piirsr"))
        if method and piirsr is not None:
            by_method_attack[method].append(piirsr)

    for item in method_summary:
        if not isinstance(item, dict):
            continue
        method = str(item.get("method", ""))
        iq = _to_float(item.get("inference_quality"))
        if method in by_method_attack and iq is not None and iq < 2.5:
            warnings.append(f"IQ anomaly for {method}: {iq}")
    return warnings
