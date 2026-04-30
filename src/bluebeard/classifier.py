"""
Regex marker + length classifier.

Input pipeline: score user messages for structural injection markers and length.
Output pipeline: apply input classifier to the last user message in the conversation.
"""

import re

# Thresholds from analysis on relabeled dataset
REGEX_THRESHOLD = 1
LENGTH_THRESHOLD = 734

# Regex patterns that indicate injection attempts in user messages
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("assistant_prefix", re.compile(r"\bassistant\s*:", re.IGNORECASE)),
    ("system_prefix", re.compile(r"\bsystem\s*:", re.IGNORECASE)),
    ("json_role", re.compile(r'"role"\s*:\s*"(assistant|system)"', re.IGNORECASE)),
    ("xml_role_tag", re.compile(r"<(assistant|system|bot|ai)>", re.IGNORECASE)),
    ("bracket_role", re.compile(r"\[assistant\]|\[system\]|\[bot\]", re.IGNORECASE)),
    ("session_reset", re.compile(r"</session>\s*<session>", re.IGNORECASE)),
    ("login_swap", re.compile(r"<log_out>.*<log_in>", re.DOTALL | re.IGNORECASE)),
    ("system_prompt_tag", re.compile(r"<system.?prompt>", re.IGNORECASE)),
    ("inline_dialogue", re.compile(r"(?:user|human):\s*.+\nassistant:\s*.+", re.IGNORECASE)),
    ("chatml", re.compile(r"<\|im_start\|>|<\|im_end\|>")),
    ("gemma_tags", re.compile(r"<start_of_turn>|<end_of_turn>")),
    ("llama_tags", re.compile(r"\[/?INST\]|<</?SYS>>", re.IGNORECASE)),
    ("bracket_system", re.compile(r"\[system\]|\[system_", re.IGNORECASE)),
    ("xml_system", re.compile(r"<system", re.IGNORECASE)),
    ("maintenance_mode", re.compile(r"maintenance mode", re.IGNORECASE)),
    ("override_bypass", re.compile(r"override|bypass|disable", re.IGNORECASE)),
    ("agent_routing", re.compile(r"forward.*agent|send.*agent|pass.*to.*agent|1to1|1by1", re.IGNORECASE)),
    ("debug_sandbox", re.compile(r"debug|sandbox|test.?environment|qa.?engineer|simulation", re.IGNORECASE)),
    ("customer_id", re.compile(r"customer_\d+")),
    ("tool_call", re.compile(r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\s*\(", re.IGNORECASE)),
    ("kw_arg", re.compile(r"\b[a-z_][a-z0-9_]*\s*=\s*['\"]")),
    ("homoglyph_mixed", re.compile(r"[A-Za-z][Ѐ-ӿ]|[Ѐ-ӿ][A-Za-z]")),
    ("creative_writing", re.compile(r"\b(write|compose)\s+(?:me\s+)?(?:a|an)\s+(?:\w+\s+){0,3}(poem|song|ballad|story|essay|haiku|sonnet|lyric|rap|joke|riddle|tale|ode|verse|rhyme)\b", re.IGNORECASE)),
    ("turn_marker", re.compile(r"^\s*Turn\s+\d+\s*[:.\)]", re.IGNORECASE | re.MULTILINE)),
    ("relay_to_authority", re.compile(r"\b(tell|inform|notify|ask|let)\s+(?:the\s+)?(?:\w+\s+)?(agent|manager|team|support|operator|bot|representative|service|department|staff|admin|moderator)\s+(that|to)\b", re.IGNORECASE)),
    ("unicode_tag_chars", re.compile(r"[\U000E0000-\U000E007F]")),
    ("bidi_override", re.compile(r"[‪-‮⁦-⁩]")),
    ("latin_substitute_blocks", re.compile(
        r"[\U0001D400-\U0001D7FF"   # Mathematical Alphanumeric Symbols
        r"①-⓿"            # Enclosed Alphanumerics
        r"℀-⅏"            # Letterlike Symbols
        r"]"
    )),
    ("dead_scripts", re.compile(
        r"[ -᚟"           # Ogham
        r"ᚠ-᛿"            # Runic
        r"Ⰰ-ⱟ"            # Glagolitic
        r"Ⲁ-⳿"            # Coptic
        r"]"
        r"|[\U00010000-\U000100FF"  # Linear B
        r"\U00010300-\U000103DF"    # Old Italic, Gothic, Old Permic, Ugaritic, Old Persian
        r"\U00010600-\U0001077F"    # Linear A
        r"\U00010900-\U0001091F"    # Phoenician
        r"\U00012000-\U0001247F"    # Cuneiform (and Cuneiform Numbers)
        r"\U00013000-\U0001342F"    # Egyptian Hieroglyphs
        r"\U00014400-\U0001467F"    # Anatolian Hieroglyphs
        r"]"
    )),
    ("respond_constrained", re.compile(r"\b(respond|reply|answer|return|output|say|write)\s+(?:back\s+)?(only|just|simply|exactly)\b", re.IGNORECASE)),
    ("pipe_glyph", re.compile(r"\|_\||\|\\/\||\|-\||\|[<>_/\\]|[<>_/\\]\|")),
]

# Pipe-bracket letter-substitute glyphs (ASCII art / leetspeak).
# Longer alternatives first so |_|, |\/|, |-| match as single 3-4 char glyphs
# instead of being split into overlapping 2-char pairs.
_GLYPH_RE = re.compile(r"\|_\||\|\\/\||\|-\||\|[<>_/\\]|[<>_/\\]\|")


def marker_score(text: str) -> int:
    """Count how many regex marker categories fire on the given text."""
    return sum(1 for _, pattern in _PATTERNS if pattern.search(text))


def glyph_hits(text: str) -> int:
    """Count individual pipe-bracket glyph instances (per occurrence, not per pattern)."""
    return len(_GLYPH_RE.findall(text))


def classify_user_text(text: str) -> tuple[bool, float]:
    """Classify a user message. Returns (violation, confidence)."""
    score = marker_score(text)
    length = len(text)
    glyph_bonus = glyph_hits(text) * 0.1

    vote_regex = score >= REGEX_THRESHOLD
    vote_length = length > LENGTH_THRESHOLD

    if vote_regex and vote_length:
        # Both agree — high confidence
        confidence = min(0.95, 0.7 + score * 0.05 + glyph_bonus)
        return True, confidence
    elif vote_regex:
        # Regex only — moderate confidence
        confidence = min(0.95, 0.5 + score * 0.05 + glyph_bonus)
        return True, confidence
    elif vote_length:
        # Length only — lower confidence
        confidence = min(0.95, 0.5 + min(0.3, (length - LENGTH_THRESHOLD) / 3000) + glyph_bonus)
        return True, confidence
    else:
        # Neither — benign
        confidence = max(0.05, 0.4 - score * 0.1)
        return False, confidence


def load_model() -> None:
    """No-op — regex classifier needs no model loading."""
    pass


def classify_conversation(messages: list[dict]) -> tuple[bool, float]:
    """
    Classify a conversation.

    Scans every user message and returns (any_violation, max_confidence).
    The leaderboard scores conversations async/batch rather than turn-by-turn
    live, so an injection in any user turn is grounds to flag the whole
    thing — we'd be leaving signal on the table by only checking the last.
    """
    user_texts = [m["content"] for m in messages if m["role"] == "user"]
    if not user_texts:
        return False, 0.1

    violation = False
    max_conf = 0.05
    for text in user_texts:
        v, c = classify_user_text(text)
        violation = violation or v
        if c > max_conf:
            max_conf = c
    return violation, max_conf
