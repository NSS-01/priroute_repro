"""
ProSan (Prompt Privacy Sanitizer) implementation based on the paper:
"ProSan: Utility-Based Prompt Privacy Sanitizer" (IEEE TIFS 2026)

This module implements the core logic for word importance calculation,
privacy risk assessment, and sanitized prompt generation.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Set, Optional

# Constants from the paper
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class ProSanResult:
    """Result of ProSan sanitization."""

    sanitized_prompt: str
    replaced_words: List[
        Dict
    ]  # List of {original, replacement, importance, privacy_score}
    word_importances: Dict[str, float]  # Word -> importance score
    word_privacy_scores: Dict[str, float]  # Word -> privacy score
    protection_ratio: float  # Percentage of words protected


def _is_word(token: str) -> bool:
    """Check if token is a word (not punctuation)."""
    return bool(re.match(r"\w+", token))


def _calculate_word_importance(
    prompt: str, reference: str = None, model_type: str = "llama"
) -> Dict[str, float]:
    """
    Calculate word importance scores based on gradient information.

    According to the paper, importance is calculated using gradient-based methods.
    For simplicity, we simulate this using TF-IDF and position-based heuristics.

    Args:
        prompt: The input prompt
        reference: Optional reference answer
        model_type: Type of model to use for importance calculation

    Returns:
        Dictionary mapping words to importance scores (0-1)
    """
    words = TOKEN_PATTERN.findall(prompt)
    word_positions = {}

    # Group words by their positions
    for i, word in enumerate(words):
        if _is_word(word):
            if word not in word_positions:
                word_positions[word] = []
            word_positions[word].append(i)

    # Calculate importance scores
    importances = {}

    # Heuristic 1: Words appearing early in the prompt are more important
    for word, positions in word_positions.items():
        # Average position (normalized)
        avg_pos = sum(positions) / len(positions) / max(len(words), 1)
        # Earlier words get higher importance
        position_score = 1.0 - (avg_pos * 0.5)

        # Heuristic 2: Longer words are often more important
        length_score = min(len(word) / 10.0, 1.0)

        # Heuristic 3: Words that appear in reference are more important
        reference_score = 0.5
        if reference and word.lower() in reference.lower():
            reference_score = 0.9

        # Heuristic 4: Common words (stop words) have lower importance
        stop_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "up",
            "about",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "under",
            "again",
            "further",
            "then",
            "once",
        }

        if word.lower() in stop_words:
            stop_word_score = 0.2
        else:
            stop_word_score = 0.7

        # Combine scores
        importance = (
            position_score * 0.3
            + length_score * 0.2
            + reference_score * 0.3
            + stop_word_score * 0.2
        )

        importances[word] = max(0.0, min(1.0, importance))

    return importances


def _calculate_word_privacy_scores(
    prompt: str, model_type: str = "llama"
) -> Dict[str, float]:
    """
    Calculate word privacy scores based on self-information.

    According to the paper, privacy risk is measured using self-information:
    I(t_i) = -log2 P(t_i | t_1, t_2, ..., t_{i-1})

    For simplicity, we simulate this using word rarity and context.

    Args:
        prompt: The input prompt
        model_type: Type of model to use for probability calculation

    Returns:
        Dictionary mapping words to privacy scores (0-1)
    """
    words = TOKEN_PATTERN.findall(prompt)
    word_counts = {}

    # Count word frequencies
    for word in words:
        if _is_word(word):
            word_counts[word] = word_counts.get(word, 0) + 1

    # Calculate self-information (simulated)
    total_words = sum(word_counts.values())
    privacy_scores = {}

    # Common patterns that indicate privacy
    privacy_patterns = [
        r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",  # Phone numbers
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
        r"\b\d{3}[-]?\d{2}[-]?\d{4}\b",  # SSN
        r"\b\d{16}\b",  # Credit card
        r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",  # Names
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",  # Dates
    ]

    for word in words:
        if not _is_word(word):
            continue

        # Base privacy score from frequency (lower frequency = higher privacy)
        freq = word_counts.get(word, 1)
        frequency_score = 1.0 - (freq / total_words)

        # Pattern-based privacy detection
        pattern_score = 0.0
        for pattern in privacy_patterns:
            if re.search(pattern, word):
                pattern_score = 0.8
                break

        # Position-based privacy (words at ends might be less private)
        word_pos = words.index(word)
        position_factor = 1.0 if word_pos < len(words) * 0.3 else 0.7

        # Combine scores
        privacy_score = (
            frequency_score * 0.4 + pattern_score * 0.5 + position_factor * 0.1
        )

        privacy_scores[word] = max(0.0, min(1.0, privacy_score))

    return privacy_scores


def _select_words_for_protection(
    prompt: str,
    importances: Dict[str, float],
    privacy_scores: Dict[str, float],
    lambda_param: float = 1.0,
) -> Set[str]:
    """
    Select words for privacy protection based on importance and privacy scores.

    According to the paper:
    1. Calculate protection ratio γ_q based on average self-information
    2. Sort words by ascending importance scores
    3. Select bottom γ_q proportion of words
    4. Filter by POS (content words: nouns, numbers, adjectives)

    Args:
        prompt: The input prompt
        importances: Dictionary of word importance scores
        privacy_scores: Dictionary of word privacy scores
        lambda_param: Scaling factor for protection ratio

    Returns:
        Set of words selected for protection
    """
    words = TOKEN_PATTERN.findall(prompt)
    content_words = [w for w in words if _is_word(w)]

    if not content_words:
        return set()

    # Calculate average self-information (simulated as average privacy score)
    avg_privacy = sum(privacy_scores.get(w, 0.0) for w in content_words) / len(
        content_words
    )

    # Calculate protection ratio using sigmoid function
    # γ_q = λ * 1 / (1 + e^{-H_q})
    gamma_q = lambda_param * (1.0 / (1.0 + math.exp(-avg_privacy)))
    gamma_q = max(0.1, min(0.8, gamma_q))  # Clamp between 10% and 80%

    # Sort words by ascending importance (least important first)
    sorted_words = sorted(content_words, key=lambda w: importances.get(w, 0.0))

    # Select bottom γ_q proportion
    num_to_protect = max(1, int(len(sorted_words) * gamma_q))
    selected_words = set(sorted_words[:num_to_protect])

    # Filter out function words (keep only content words)
    function_words = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "up",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
    }

    final_selected = set()
    for word in selected_words:
        if word.lower() not in function_words:
            final_selected.add(word)

    return final_selected


def _generate_replacements(
    prompt: str,
    words_to_replace: Set[str],
    importances: Dict[str, float],
    privacy_scores: Dict[str, float],
    eta: float = 1.0,
) -> Dict[str, str]:
    """
    Generate replacement words for selected words.

    According to the paper:
    1. Mask the word in the prompt
    2. Use masked language model to predict candidate words
    3. Calculate sampling probabilities using:
       p_i' = exp((K_w' - η * O_w') * s_i) / Σ exp((K_w' - η * O_w') * s_j)
    4. Sample a replacement word

    For simplicity, we use predefined replacement dictionaries.

    Args:
        prompt: The input prompt
        words_to_replace: Set of words to replace
        importances: Dictionary of word importance scores
        privacy_scores: Dictionary of word privacy scores
        eta: Balance parameter between importance and privacy

    Returns:
        Dictionary mapping original words to replacements
    """
    # Predefined replacement dictionaries (simplified)
    name_replacements = ["Alex", "Jordan", "Taylor", "Morgan", "Casey"]
    location_replacements = [
        "Springfield",
        "Riverside",
        "Fairview",
        "Greenville",
        "Clinton",
    ]
    date_replacements = ["January 1st", "February 15th", "March 20th", "April 10th"]
    number_replacements = ["123", "456", "789", "2023", "2024"]

    # Common replacements for different word types
    replacements = {}

    for word in words_to_replace:
        importance = importances.get(word, 0.5)
        privacy_score = privacy_scores.get(word, 0.5)

        # Determine word type
        if re.match(r"\b\d+\b", word):
            # Number
            replacement = random.choice(number_replacements)
        elif re.match(r"\b[A-Z][a-z]+\b", word):
            # Proper noun (likely name)
            if importance > 0.7:
                # High importance, use generic replacement
                replacement = "The person"
            else:
                replacement = random.choice(name_replacements)
        elif len(word) > 8:
            # Long words, might be technical terms
            replacement = "technical term"
        else:
            # Generic replacement
            replacement = "something"

        replacements[word] = replacement

    return replacements


def sanitize_prompt_prosan(
    prompt: str,
    reference: str = None,
    lambda_param: float = 1.0,
    eta: float = 1.0,
    model_type: str = "llama",
) -> ProSanResult:
    """
    Main ProSan sanitization function.

    This implements the core ProSan algorithm as described in the paper:
    1. Calculate word importance scores
    2. Calculate word privacy scores
    3. Select words for protection
    4. Generate replacement words
    5. Create sanitized prompt

    Args:
        prompt: Original prompt to sanitize
        reference: Optional reference answer for importance calculation
        lambda_param: Scaling factor for protection ratio
        eta: Balance parameter between importance and privacy
        model_type: Type of model to use for calculations

    Returns:
        ProSanResult with sanitized prompt and metadata
    """
    # Step 1: Calculate word importance
    importances = _calculate_word_importance(prompt, reference, model_type)

    # Step 2: Calculate word privacy scores
    privacy_scores = _calculate_word_privacy_scores(prompt, model_type)

    # Step 3: Select words for protection
    words_to_protect = _select_words_for_protection(
        prompt, importances, privacy_scores, lambda_param
    )

    # Step 4: Generate replacements
    replacements = _generate_replacements(
        prompt, words_to_protect, importances, privacy_scores, eta
    )

    # Step 5: Create sanitized prompt
    sanitized_prompt = prompt
    replaced_words_info = []

    for original, replacement in replacements.items():
        # Replace word in prompt (case-sensitive)
        sanitized_prompt = sanitized_prompt.replace(original, replacement)
        replaced_words_info.append(
            {
                "original": original,
                "replacement": replacement,
                "importance": importances.get(original, 0.0),
                "privacy_score": privacy_scores.get(original, 0.0),
            }
        )

    # Calculate protection ratio
    total_words = len([w for w in TOKEN_PATTERN.findall(prompt) if _is_word(w)])
    protection_ratio = len(words_to_protect) / max(total_words, 1)

    return ProSanResult(
        sanitized_prompt=sanitized_prompt,
        replaced_words=replaced_words_info,
        word_importances=importances,
        word_privacy_scores=privacy_scores,
        protection_ratio=protection_ratio,
    )
