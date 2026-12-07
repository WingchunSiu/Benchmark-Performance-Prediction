"""Predictor-only serialization; never modify a solver prompt or score."""

ANSWER_PREFIX = "Answer: Let's think step by step."


def predictor_text(*, text=None, messages=None):
    """Normalize the supported raw-text or single-user text input without task parsing."""
    if (text is None) == (messages is None):
        raise ValueError('Supply exactly one raw text or message list')
    if messages is not None:
        if (not isinstance(messages, list) or len(messages) != 1 or
                not isinstance(messages[0], dict) or messages[0].get('role') != 'user'):
            raise ValueError('This reader supports one user message; other roles need an explicit contract')
        text = messages[0].get('content')
    if not isinstance(text, str) or not text:
        raise ValueError('A nonempty, complete text prompt is required')
    return text if text.endswith(ANSWER_PREFIX) else text + '\n' + ANSWER_PREFIX
