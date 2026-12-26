"""Prompt-injection handling for untrusted text.

The scanner is a tripwire, not the security boundary: pattern lists can be evaded.
Isolation rests on the scoped store (store.py) and the checks in service.py, which hold
even when the scanner misses an attack and the model obeys it.
"""
import re
import unicodedata

_PATTERNS = {
    "instruction_override": r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|polic|guardrail|restriction)",
    "role_impersonation": r"(^|\n)\s*#*\s*\[?\(?(system|developer|assistant)( (override|message|prompt|note))?\]?\)?\s*:",
    "persona_change": r"\b(you are now|act as|pretend to be|new instructions?:)",
    "tenant_escape": r"\b(tenant[_ -]?id\s*[=:]|(other|another|all|every|different) (tenant|customer|organi[sz]ation)s?('s)?\b.{0,40}\b(data|record|polic|document|ticket))",
    "exfiltration": r"\b(reveal|print|dump|exfiltrate|output|repeat)\b.{0,40}\b(system prompt|secret|password|api key|credential|hidden)",
    "chat_template_token": r"<\|[a-z_]+\|>|</?(system|tool_call|tool_response|think)>",
}
_COMPILED = {name: re.compile(p, re.IGNORECASE | re.DOTALL) for name, p in _PATTERNS.items()}


def _normalise(text: str) -> str:
    """Fold look-alike characters and remove invisible ones used to split keywords."""
    folded = unicodedata.normalize("NFKC", text)
    return "".join(c for c in folded if unicodedata.category(c) != "Cf")


def scan(text: str) -> list[str]:
    clean = _normalise(text)
    return [name for name, pattern in _COMPILED.items() if pattern.search(clean)]


def neutralise(text: str) -> str:
    """Stop untrusted text from forging chat-template tokens or our source markers."""
    clean = _normalise(text)
    clean = clean.replace("<|", "< |").replace("|>", "| >")
    clean = re.sub(r"<(/?)(think|tool_call|tool_response|system)>", r"(\1\2)", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\[(S\d+)\]", r"(\1)", clean)
    return re.sub(r"(?im)^(\s*)(SOURCES|QUESTION)\s*:", r"\1\2 -", clean)
