"""Deterministic consistency checks against only the current prompt's evidence."""

import re

from src.morph_probe import RELIABILITY_THRESHOLD
from src.report_text import (MORPHOLOGY_FEATURES, VOLTAGE_RE, canonical_lead, claimed_polarities,
                             clauses, lead_names, negated, polarities, report_texts)

_DIAGNOSES = {
    "NORM": r'\b(?:NORM|normal (?:ECG|electrocardiogram)|(?:ECG|electrocardiogram) (?:is )?(?:classified as )?normal|'
            r'within normal limits|no (?:significant )?ECG abnormalities)\b|正常心电图',
    "MI": r'\b(?:MI|[NS]?STEMI|infarct\w*|myocardial necrosis)\b|心肌梗死',
    "STTC": r'\b(?:STTC|ST\s*[-–/]\s*T\s+(?:wave\s+)?(?:chang\w*|abnormal\w*)|'
            r'repolarization (?:abnormal\w*|chang\w*)|nonspecific ST (?:chang\w*|abnormal\w*))\b|ST[‑–/-]T改变',
    "CD": r'\b(?:CD|conduction (?:disturbance|delay|defect|abnormality|block)|'
          r'(?:bundle[ -]branch|fascicular|atrioventricular|AV|heart) block|'
          r'[LR]BBB|I[V]?CD|LAFB|LPFB|intraventricular delay|WPW|pre[ -]?excitation)\b|传导(?:阻滞|异常)',
    "HYP": r'\b(?:HYP|LVH|RVH|hypertroph\w*)\b|(?:心肌|心室|左室|右室)肥厚',
}
_OTHER = re.compile(
    r'\b(?:hypertension|pericarditis|myocarditis|cardiomyopathy|atrial (?:fibrillation|flutter)|'
    r'ventricular (?:tachycardia|fibrillation)|supraventricular tachycardia|'
    r'hyp[eo]r?kalemia|hypercalcemia|hypocalcemia|pulmonary embolism|pacemaker|paced rhythm|'
    r'(?:sinus|atrial) arrhythmia|ectopy|(?:premature (?:atrial|ventricular) (?:beats|complexes))|'
    r'(?:myocardial )?isch[ae]mia|AFib|AF|PVCs?|PACs?|long QT(?: syndrome)?|Brugada(?: syndrome)?)\b|高血压',
    re.I,
)
_MODEL_ONLY = re.compile(
    r'\b(?:NORM (?:score|probability|flag|threshold)|(?:the )?(?:model|classifier) (?:also )?'
    r'(?:flags?|scores?|triggered|crossed) NORM|NORM (?:also )?(?:crossed|met|exceeded|triggered))\b',
    re.I,
)


def diagnosis_statements(text):
    """Extract affirmative and denied diagnoses, with NORM threshold notes treated as model metadata."""
    for clause in clauses(text):
        clause = _MODEL_ONLY.sub('model threshold', clause)
        for code, pattern in _DIAGNOSES.items():
            for match in re.finditer(pattern, clause, re.I):
                tail = clause[match.end():]
                if re.match(r'\s+(?:subtypes?|territor(?:y|ies)|location|localization|acuity|criteria)\b', tail, re.I):
                    continue
                yield code, negated(clause, match.start(), match.end())
        for match in _OTHER.finditer(clause):
            if not negated(clause, match.start(), match.end()):
                yield match.group(), False


def verify_report(report, evidence, *, diagnosis_only=False):
    issues = []
    expected = {code for code, value in evidence['classifier'].items() if value['positive']}
    actual = set(report['primary_diagnoses'])

    def add(kind, detail, fix):
        issue = {"type": kind, "detail": detail, "repair": fix}
        if issue not in issues:
            issues.append(issue)

    if actual != expected:
        add("diagnosis_set", f"Expected {sorted(expected)}, received {sorted(actual)}",
            f"Set primary_diagnoses to exactly {sorted(expected)}.")
    texts = report_texts(report)
    stated = {code for code, denied in diagnosis_statements(report['clinical_report']) if not denied}
    required_in_prose = expected - {'NORM'} if expected - {'NORM'} else expected
    for code in sorted(required_in_prose - stated):
        add("diagnosis_missing_in_text", code, f"Explicitly describe the classifier-positive category {code} in clinical_report.")
    for text in texts:
        for code, denied in diagnosis_statements(text):
            if not denied and code not in expected:
                add("unsupported_diagnosis", code, f"Remove the unsupported diagnosis {code} from text.")
            if denied and code in expected and not (code == 'NORM' and expected - {'NORM'}):
                add("diagnosis_contradiction", code, f"Do not negate the classifier-positive category {code}.")
            if code == 'NORM' and not denied and expected - {'NORM'}:
                add("normal_and_disease", "Normal ECG asserted with disease",
                    "Describe positive diseases. If needed, say 'NORM threshold also crossed' without diagnosing normality.")
    if diagnosis_only:
        return issues

    allowed = set(evidence.get('morphology', {}).get('allowed_leads', []))
    if not expected - {'NORM'}:
        allowed = set()
    used = {canonical_lead(lead) for lead in report['abnormal_leads']}
    used.update(canonical_lead(item['lead']) for item in report['morphological_findings'])
    used.update(lead for text in texts for lead in lead_names(text))
    for lead in sorted(used - allowed):
        add("lead_whitelist", lead, f"Remove {lead} everywhere. Evidence leads: {sorted(allowed)}.")

    morphology = evidence.get('morphology', {})
    record_high = morphology.get('q_morph', 0) >= RELIABILITY_THRESHOLD
    measured = morphology.get('lead_measurements', {}) if record_high else {}

    def validated(lead, feature):
        item = measured.get(lead, {})
        if (item.get('q_morph', 0) < RELIABILITY_THRESHOLD
                or item.get(f'{feature.lower()}_reliability') == 'low'):
            return None, None
        polarity, voltage = MORPHOLOGY_FEATURES[feature]
        return item.get(polarity), item.get(voltage)

    for lead, feature, polarity in sorted(claimed_polarities(report)):
        measured_polarity, _ = validated(lead, feature)
        if measured_polarity is not None and polarity != measured_polarity:
            add("morphology_polarity", f"{lead} {feature}: {polarity} vs {measured_polarity}",
                f"Describe {lead} {feature} as {measured_polarity} or omit this finding.")

    sokolow = morphology.get('global', {}).get('sokolow_lyon_mv') if record_high else None
    voltage_sources = [('Sokolow-Lyon', sokolow)]
    for lead in measured:
        voltage_sources.extend((f'{lead} {feature}', validated(lead, feature)[1])
                               for feature in MORPHOLOGY_FEATURES)
    for item in report['morphological_findings']:
        value = item['value_mv']
        _, measured_voltage = validated(canonical_lead(item['lead']), item['feature'])
        if value is not None and not _matches(value, measured_voltage):
            add("unsupported_voltage", f"{item['lead']} {item['feature']}: {value} mV",
                "Set unsupported value_mv fields to null. Retain only directly supplied measurements.")
    for text in texts:
        for clause in clauses(text):
            locations = lead_names(clause)
            features = {feature for _, feature, _ in polarities(clause)}
            if not features:
                if re.search(r'\bST(?:\b|J)', clause, re.I):
                    features.add('ST')
                if re.search(r'\bT(?:[- ]wave|\b)', clause, re.I):
                    features.add('T')
            if locations and features:
                valid = [value for label, value in voltage_sources
                         if label in {f'{lead} {feature}' for lead in locations for feature in features}]
            elif re.search(r'Sokolow|voltage index', clause, re.I):
                valid = [voltage_sources[0][1]]
            else:
                valid = []  # A numeric claim needs an identifiable source.
            for match in VOLTAGE_RE.finditer(clause):
                value = float(match[1].replace('−', '-').replace(' ', '').replace(',', '.'))
                if match[2].lower() in {'μv', 'µv'}:
                    value /= 1000
                if not any(_matches(value, measured_value) for measured_value in valid):
                    add("unsupported_voltage", match.group(),
                        "Omit the voltage or use the exact signed value for the named lead and feature.")
    return issues


def _matches(value, measured):
    return measured is not None and abs(value - measured) <= .0051
