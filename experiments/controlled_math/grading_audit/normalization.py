"""Bounded candidate checks for two manually confirmed answer-format issues.

These functions propose comparisons. They do not overwrite existing grades.
"""
import re


def boxed(text):
    for match in reversed(list(re.finditer(r"\\boxed\{", text))):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth == 0:
            return text[match.start():end]
    return ""


def unbox(text):
    final = boxed(text)
    if final:
        return final[len("\\boxed{"):-1].strip()
    return text.strip().strip("$").strip()


def unwrap_text(text):
    text = text.strip()
    # Only simple literal wrappers. Leave arbitrary LaTeX expressions intact.
    return re.sub(r"\\(?:text|mathrm|mbox)\{([^{}]*)\}", r"\1", text).strip()


def conic_codes(text):
    text = unwrap_text(unbox(text))
    if not re.fullmatch(r"[CEHP](?:\s*[,;]\s*[CEHP])+", text):
        return None
    return tuple(sorted(re.findall(r"[CEHP]", text)))


def degree_amount(text, allow_bare=False):
    text = unwrap_text(unbox(text))
    match = re.fullmatch(r"(.+?)\s*\^\s*(?:\{\s*\\circ\s*\}|\\circ)\s*\.?", text)
    if match:
        amount = match.group(1).strip()
    elif allow_bare and not re.search(r"\\circ|degree|[A-Za-z%]", text):
        amount = text
    else:
        return None
    if not amount or re.search(r"[,;=<>]|\\(?:text|mathrm|mbox|circ)", amount):
        return None
    return amount


def family(question, reference):
    q = question.lower()
    if (all(word in q for word in ["conic", "circle", "ellipse", "hyperbola", "parabola"])
            and not re.search(r"respectively|in (?:that |the )?order", q)
            and conic_codes(reference) is not None):
        return "conic_categories"
    if (degree_amount(reference) is not None
            and (re.search(r"degrees?|degree measure", q) or r"\angle" in question)):
        return "degree_notation"
    return None


def candidate_comparison(question, reference, answer):
    kind = family(question, reference)
    if kind == "conic_categories":
        prediction = conic_codes(answer)
        if prediction is not None:
            return kind, (conic_codes(reference), prediction)
    if kind == "degree_notation":
        prediction = degree_amount(answer, allow_bare=True)
        if prediction is not None:
            return kind, (degree_amount(reference), prediction)
    return kind, None
