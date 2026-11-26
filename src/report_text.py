"""Shared ECG text tokenization. No classifier, verifier, or gold-label state."""

import re

MORPHOLOGY_FEATURES = {'ST': ('st_polarity', 'st_j40_mv'), 'T': ('t_polarity', 't_wave_mv')}

from src.dataset import LEAD_NAMES

_LEAD = r'(?:aV[RLF]|V[1-9]|I{1,3})'
LEAD_RE = re.compile(rf'(?<!\w){_LEAD}(?!\w)', re.I)
_RANGE = re.compile(rf'(?<!\w)({_LEAD})\s*[-–—−]\s*(V?[1-9]|I{{1,3}})(?!\w)', re.I)
VOLTAGE_RE = re.compile(r'([+\-−]?\s*(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*(mV|millivolts?|μV|µV)\b', re.I)
_ST = r'\bST(?:[- ]segment|[- ]J\+40(?:\s*ms)?)?\s*(?:(?:is|are|was)\s+)?'
_T = r'\bT(?:[- ]waves?)?\s*(?:(?:is|are|was)\s+)?'
_POLARITIES = {
    'ST': {'elevated': r'elevat\w*|raised', 'depressed': r'depress\w*',
           'isoelectric': r'isoelectric|flat|at baseline'},
    'T': {'inverted': r'inver(?:t\w*|sion)|negative', 'upright': r'upright|positive',
          'flat_or_biphasic': r'flat(?:ten\w*)?(?: or biphasic)?|biphasic'},
}
_CLAUSE = re.compile(r'(?<!\d)\.(?=\s|$)|(?<=\d)\.(?=\s+[A-Z]|$)|[;\n!?。]|\b(?:whereas|but|however)\b', re.I)


def canonical_lead(lead):
    return lead.strip().upper()


def lead_names(text):
    leads = {canonical_lead(match.group()) for match in LEAD_RE.finditer(text)}
    for match in _RANGE.finditer(text):
        start, end = map(canonical_lead, match.groups())
        if start.startswith('V') and end[-1:].isdigit():
            lo, hi = sorted((int(start[1:]), int(end[-1])))
            leads.update(f'V{n}' for n in range(lo, hi + 1))
        elif start in LEAD_NAMES[:3] and end in LEAD_NAMES[:3]:
            lo, hi = sorted((len(start), len(end)))
            leads.update('I' * n for n in range(lo, hi + 1))
    # A stand-alone English pronoun / grade is not a lead.
    if 'I' in leads and not re.search(
            r'\b(?:leads?|导联)\s+I\b|\bI\s*(?:[,/–-]|and\b)|'
            r'(?:\bin|\bacross|\bof|\bfrom)\s+(?:(?:leads?)\s+)?I\b|\bI\s+导联|'
            r'\bI\s+(?:shows?|with|demonstrates?)\b|\b(?:morphology|evidence)\s+I\b', text, re.I):
        leads.discard('I')
    return leads


def clauses(text):
    return [section.strip() for section in _CLAUSE.split(text) if section.strip()]


def negated(clause, start, end):
    before = clause[:start].lower()
    after = clause[end:end + 32].lower()
    return bool(re.search(r'\b(?:no|without|absent|not|negative for|free of|rules? out|unlikely|'
                          r'no evidence (?:of|for))\s+(?:[\w-]+\s+){0,5}$', before)
                or re.match(r'\s+(?:(?:is|are|was)\s+)?(?:absent|excluded|not (?:present|seen|supported|evident))\b', after)
                or re.search(r'(?:无|未见|没有|排除)\s*$', before))


_LEAD_ITEM = rf'(?:V[1-9]\s*[-–—−]\s*V?[1-9]|{_LEAD})'
_AFTER_LEADS = re.compile(
    rf"\b(?:in|across|at|of|on)\s+(?:leads?\s+)?({_LEAD_ITEM}(?:\s*(?:[-–—,/]|and)\s*{_LEAD_ITEM})*)", re.I)
_SUBJECT_LEADS = re.compile(
    rf"((?:lead[s]?\s+)?{_LEAD}(?:\s*(?:[-–—,/]|and)\s*{_LEAD})*)"
    r"\s+(?:(?:shows?|demonstrates?|exhibits?|has|have|with)\s+)?(?:(?:an?|the)\s+)?$", re.I)


def _explicit_locations(text):
    matched = _AFTER_LEADS.search(text)
    return lead_names('leads ' + matched[1]) if matched else set()


def polarities(text):
    """Yield affirmative, explicitly lead-linked polarity assertions."""
    for clause in clauses(text):
        matches = []
        for feature, descriptions in _POLARITIES.items():
            word = _ST if feature == 'ST' else _T
            for polarity, descriptor in descriptions.items():
                pattern = rf'{word}(?:{descriptor})\b|\b(?:{descriptor})\s+{word}'
                matches.extend((m.start(), m.end(), feature, polarity) for m in re.finditer(pattern, clause, re.I))
        matches.sort()
        if not matches:
            continue
        rhs = [clause[end:matches[i + 1][0] if i + 1 < len(matches) else len(clause)]
               for i, (_, end, _, _) in enumerate(matches)]
        last_locations = set()
        for i, (start, end, feature, polarity) in enumerate(matches):
            direct = _explicit_locations(rhs[i])
            before = clause[matches[i - 1][1] if i else 0:start]
            subject = _SUBJECT_LEADS.search(before)
            previous_list = _AFTER_LEADS.search(before)
            if not direct and subject and (not previous_list or previous_list.end() <= subject.start()):
                direct = lead_names('leads ' + subject[1])
            if not direct and not i:
                direct = _explicit_locations(before)
            if not direct and i + 1 < len(matches) and _linked(rhs[i]):
                direct = _explicit_locations(rhs[i + 1])
            if not direct and i and _linked(rhs[i - 1]):
                direct = last_locations
            if not negated(clause, start, end):
                for lead in sorted(direct):
                    yield lead, feature, polarity
            last_locations = direct


def _linked(text):
    return bool(re.fullmatch(r'\s*(?:and|with|plus|and associated)\s*(?:(?:an?|the)\s+)?', text, re.I))


def report_texts(report):
    return [report['clinical_report'], report['rhythm_and_rate'], *report['evidence_trace']]


def claimed_polarities(report):
    structured = {(canonical_lead(item['lead']), item['feature'], item['polarity'])
                  for item in report['morphological_findings']}
    return structured | {claim for text in report_texts(report) for claim in polarities(text)}
