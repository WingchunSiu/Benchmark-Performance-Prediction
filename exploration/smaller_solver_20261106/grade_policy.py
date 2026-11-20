"""Versioned checker, shared by both solvers in the matched replication."""
import re

from normalization import boxed, candidate_comparison, unbox

VERSION = 'cs467-controlled-v2-20261106'


def asks_percentage(question):
    return bool(re.search(r'\b(?:what|which)\s+(?:percent|percentage)\b|\b(?:what|find|calculate|determine|compute)\s+(?:is\s+)?(?:the\s+)?(?:percent|percentage)\b|\bas\s+a\s+percent(?:age)?\b',question,re.I))


def basic(question, gold, answer):
    from math_verify import parse, verify
    target = parse(gold)
    parsed = parse(answer) if answer else []
    raw = bool(verify(target,parsed)) if parsed else False
    correct, percent = raw, False
    if not correct and '%' in answer and '%' not in gold and asks_percentage(question):
        p = parse(answer.replace('\\%','').replace('%',''))
        correct = bool(verify(target,p)) if p else False
        percent = correct
    return correct, raw, bool(parsed), percent


def grade_answer(row, sample):
    final = boxed(sample['text'])
    old_gold = row['original_gold']; gold = row['gold']
    legacy, raw, parsed, old_percent = basic(row['problem'],old_gold,final)
    correct, _, _, percent = basic(row['problem'],gold,final)
    reason = []
    if gold != old_gold:
        reason.append('verified_reference_correction')
    kind, pair = candidate_comparison(row['problem'],gold,final)
    if not correct and pair is not None:
        from math_verify import parse, verify
        accepted = (pair[0]==pair[1]) if kind=='conic_categories' else bool(verify(parse('\\boxed{'+pair[0]+'}'),parse('\\boxed{'+pair[1]+'}')))
        if accepted:
            correct = True; reason.append(kind)
    yesno = re.fullmatch(r'\\boxed\{\s*(?:\\text\{)?(Yes|No)(?:\})?\s*\}',gold,re.I)
    if not correct and yesno:
        text = final.replace('\\boxed{','',1).replace('\\text{','',1).strip()
        m = re.match(r'(Yes|No)\b',text,re.I)
        if m and m.group(1).lower()==yesno.group(1).lower():
            correct=True; reason.append('yes_no_normalization')
    canonical = re.fullmatch(r'\\boxed\{([A-D])\}',final)
    direct = None
    if row['role']=='test' and row['group'].startswith('mmlu_') and canonical:
        direct = canonical.group(1)==unbox(gold).strip('$').strip()
        assert direct==correct, (row['index'],'canonical_choice_disagreement')
    return {'correct': bool(correct), 'legacy_correct': bool(legacy), 'raw_correct': raw,
            'parsed': parsed, 'missing_box': not bool(final),
            'truncated': sample['finish_reason']=='length', 'tokens': sample['tokens'],
            'percent_unit_fixed': percent, 'label_changed': bool(correct)!=bool(legacy),
            'change_reasons': reason, 'canonical_choice': direct}
