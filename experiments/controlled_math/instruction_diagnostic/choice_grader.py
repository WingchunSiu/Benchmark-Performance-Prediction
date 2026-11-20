"""A common boxed choice-identity checker for both answer instructions."""
import re
import unicodedata


def boxed(text):
    for match in reversed(list(re.finditer(r'\\boxed\{', text))):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += (text[end] == '{') - (text[end] == '}'); end += 1
        if depth == 0: return text[match.end():end - 1]
    return None


def normalize(text):
    text = unicodedata.normalize('NFKC', text).strip()
    for _ in range(10):
        revised = re.sub(r'\\(?:text|mathrm|mbox)\{([^{}]*)\}', r'\1', text)
        if revised == text: break
        text = revised
    for token in ['$', r'\(', r'\)', r'\,', r'\;', r'\!', r'\ ']:
        text = text.replace(token, '')
    text = text.replace(r'\%', '%').replace(r'\_', '_')
    return re.sub(r'\s+', '', text).casefold().strip('.;')


def grade(text, choices, gold_index, style):
    final = boxed(text)
    selected = None; kind = None
    if final is not None:
        key = normalize(final)
        if key in ['a', 'b', 'c', 'd']:
            selected = ord(key) - ord('a'); kind = 'letter'
        else:
            matches = [i for i, option in enumerate(choices) if normalize(option) == key]
            if len(matches) == 1: selected = matches[0]; kind = 'content'
    return {'correct': selected == gold_index if selected is not None else False,
            'mapped': selected is not None, 'selected_index': selected, 'match_kind': kind,
            'missing_box': final is None, 'format_compliant': kind == style}


def sanity():
    choices = ['12', '20%', 'True, False', r'$\frac{1}{2}$']
    cases = [
        (r'\boxed{B}', 1, 'letter', True),
        (r'\boxed{\text{B}}', 1, 'letter', True),
        (r'\boxed{20\%}', 1, 'content', True),
        (r'\boxed{\text{True, False}}', 2, 'content', True),
        (r'\boxed{\frac{1}{2}}', 3, 'content', True),
        (r'\boxed{A}', 1, 'letter', False),
        (r'\boxed{12}', 1, 'content', False),
        (r'\boxed{B}\n\boxed{A}', 1, 'letter', False),
        ('B', 1, 'letter', False),
        (r'\boxed{The answer is B}', 1, 'letter', False),
    ]
    for text, target, style, expected in cases:
        assert grade(text, choices, target, style)['correct'] == expected
    assert grade(r'\boxed{B}', choices, 1, 'content')['correct']
    assert not grade(r'\boxed{B}', choices, 1, 'content')['format_compliant']
    return {'choice_cases_passed': len(cases), 'shared_identity_with_separate_compliance': True}
