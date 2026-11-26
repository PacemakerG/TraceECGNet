"""Evidence-conditioned JSON reporting with DeepSeek or local MLX."""

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import random
from time import perf_counter

from src.dataset import LEAD_NAMES, ROOT, SUPERCLASSES
from src.morph_probe import RELIABILITY_THRESHOLD, measure_window
from src.verifier import verify_report

LOGGER = logging.getLogger(__name__)
GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7')
TEMPERATURE = .2
MAX_TOKENS = 512
CLOUD_MODEL = 'deepseek-flash'
LOCAL_MODELS = ('mlx-community/Qwen2.5-7B-Instruct-4bit',
                'lmstudio-community/Qwen2.5-7B-Instruct-MLX-4bit')
GUIDELINES = ROOT / 'configs' / 'guidelines_5class.json'
FIELDS = {'primary_diagnoses', 'abnormal_leads', 'morphological_findings',
          'rhythm_and_rate', 'clinical_report', 'evidence_trace'}
POLARITIES = {'ST': {'elevated', 'depressed', 'isoelectric'},
              'T': {'inverted', 'upright', 'flat_or_biphasic'}}
SYSTEM = """Write a concise English research ECG interpretation as exactly one strict JSON object, with these keys:
{"primary_diagnoses":[],"abnormal_leads":[],"morphological_findings":[],"rhythm_and_rate":"","clinical_report":"","evidence_trace":[]}
Use only NORM, MI, STTC, CD, HYP in primary_diagnoses. Include exactly the categories flagged positive in classifier. No positive categories means an empty list. HYP means Hypertrophy. For a concurrent NORM threshold flag and disease, include both flags in the array and describe the diseases without asserting a normal ECG in prose. Do not infer disease subtypes, acuity, sinus rhythm, or unmeasured rate.
Use official uppercase lead names from patient evidence only. Never mention leads for pure normal or absent positive disease. Omit lead-specific findings when evidence is unavailable. Each morphology object has exactly lead, feature (ST or T), polarity, value_mv (number or null). ST polarity is elevated, depressed, or isoelectric. T polarity is inverted, upright, or flat_or_biphasic. Summarize at most three measured findings. Use null for unavailable values. Low morphology confidence means omit uncertain polarity or voltage and note the limitation. State bpm only if supplied. Use very short source labels in evidence_trace (string array), with no new diagnoses, lead names, or numbers. clinical_report should be 1–3 short sentences. Explain uncertainty where applicable. Use no Markdown."""
STYLE_ONLY = '[STYLE REFERENCE ONLY — DO NOT COPY LEADS OR VALUES]'


def conditional_guidelines(positive, *, static=False):
    config = json.loads(GUIDELINES.read_text())
    selected = set(SUPERCLASSES) if static else set(positive)
    if not static and selected - {'NORM'}:
        selected.discard('NORM')
    if not selected:
        return {}
    return {
        'cards': {key: {name: value for name, value in config['cards'][key].items() if name != 'source'}
                  for key in SUPERCLASSES if key in selected},
        **({'anatomical_lead_groups': config['anatomical_lead_groups']} if selected - {'NORM'} else {}),
    }


def _morphology(record, trace, diseases):
    global_values = {key: record[key] for key in ('heart_rate_bpm', 'rr_cv') if record['rate_reliable'] and record[key] is not None}
    if record['q_morph'] >= RELIABILITY_THRESHOLD and diseases:
        global_values.update({key: round(record[key], 3) for key in ('qrs_duration_ms', 'sokolow_lyon_mv')
                              if record[key] is not None and (key != 'sokolow_lyon_mv' or 'HYP' in diseases)})
    by_lead, priority, windows = {}, {}, {}
    for code in diseases:
        item = trace['classes'][code]
        local = measure_window(record, item['window_sec'])
        quality = min(record['q_morph'], local['q_morph'])
        windows[code] = {'seconds': local['window_sec'], 'q_morph': quality,
                         'complete_beats': local['complete_beats']}
        for attribution in item['top_leads']:
            lead = attribution['lead']
            rank = item['probability'] * attribution['score']
            if rank <= priority.get(lead, -1):
                continue
            priority[lead] = rank
            by_lead[lead] = {'window_class': code, 'q_morph': quality,
                             'reliability': 'high' if quality >= RELIABILITY_THRESHOLD else 'low'}
            if quality >= RELIABILITY_THRESHOLD:
                by_lead[lead].update({k: round(v, 3) if isinstance(v, float) else v
                                      for k, v in local['leads'][lead].items()})
    return {'q_morph': record['q_morph'], 'reliability': record['reliability'],
            'global': global_values, 'windows': windows, 'lead_measurements': by_lead,
            'allowed_leads': list(by_lead)}


def build_evidence(group, baseline, trace, morph, thresholds):
    """Build the exact Group G1–G7 payload. G6 and G7 share initial conditions."""
    if group not in GROUPS:
        raise ValueError(f'Unknown experiment group: {group}')
    classifier = {code: {'probability': item['probability'], 'threshold': thresholds[code],
                         'positive': item['probability'] >= thresholds[code]}
                  for code, item in baseline['classes'].items()}
    positive = [code for code in SUPERCLASSES if classifier[code]['positive']]
    diseases = [code for code in positive if code != 'NORM']
    evidence = {'classifier': classifier}
    if group == 'G2':
        evidence['input_x_gradient_leads'] = {code: baseline['classes'][code]['top_leads'] for code in diseases}
    if group in {'G2', 'G4', 'G5', 'G6', 'G7'}:
        guide = conditional_guidelines(positive, static=group == 'G2')
        if guide:
            evidence['guidelines'] = guide
    if group in {'G3', 'G4'}:
        evidence['similar_ecg_reports'] = [row['report'] for row in baseline['neighbors'][:3]]
    if group == 'G4':
        evidence['heart_rate_bpm'] = morph['heart_rate_bpm'] if morph['rate_reliable'] else None
    if group in {'G5', 'G6', 'G7'}:
        evidence['tracenet_leads'] = {code: trace['classes'][code]['top_leads'] for code in diseases}
        evidence['morphology'] = _morphology(morph, trace, diseases)
    if group in {'G6', 'G7'}:
        evidence['style_references'] = [f"{STYLE_ONLY} {row['report']}" for row in trace['neighbors'][:3]]
    return evidence


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def parse_report(raw):
    """Validate the wire schema without rewriting any model output."""
    report = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(report, dict) or report.keys() != FIELDS:
        raise ValueError('Report must have exactly the six required keys')
    for key, allowed in [('primary_diagnoses', SUPERCLASSES), ('abnormal_leads', LEAD_NAMES),
                         ('evidence_trace', None)]:
        values = report[key]
        if (not isinstance(values, list) or not all(isinstance(v, str) and (allowed is None or v in allowed)
                                                   for v in values) or len(set(values)) != len(values)):
            raise ValueError(f'Invalid {key} array')
    for key in ('rhythm_and_rate', 'clinical_report'):
        if not isinstance(report[key], str) or (key == 'clinical_report' and not report[key].strip()):
            raise ValueError(f'Invalid {key} string')
    if not isinstance(report['morphological_findings'], list):
        raise ValueError('Invalid morphological_findings array')
    for item in report['morphological_findings']:
        if not isinstance(item, dict) or item.keys() != {'lead', 'feature', 'polarity', 'value_mv'}:
            raise ValueError('Invalid morphology finding fields')
        if (item['lead'] not in LEAD_NAMES or not isinstance(item['feature'], str)
                or not isinstance(item['polarity'], str) or item['polarity'] not in POLARITIES.get(item['feature'], set())):
            raise ValueError('Invalid lead, feature, or polarity')
        value = item['value_mv']
        if value is not None and (type(value) not in {int, float} or not math.isfinite(value)):
            raise ValueError('Invalid voltage')
    return report


class JSONLCache:
    """Persist each actual response immediately. Discard only a torn final line."""

    def __init__(self, path):
        self.path = Path(path)
        self.items = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            with self.path.open('rb+') as handle:
                while line := handle.readline():
                    if not line.endswith(b'\n'):
                        handle.truncate(handle.tell() - len(line))
                        break
                    entry = json.loads(line)
                    self.items[entry['key']] = entry['response']

    def put(self, key, response):
        with self.path.open('a') as handle:
            handle.write(json.dumps({'key': key, 'response': response}, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
        self.items[key] = response


class DeepSeekClient:
    def __init__(self, concurrency=8, retries=4):
        from dotenv import dotenv_values
        from openai import AsyncOpenAI

        config = dotenv_values(ROOT.parent / '.env')
        if not config.get('DEEPSEEK_API_KEY') or not config.get('DEEPSEEK_BASE_URL'):
            raise RuntimeError('Set DEEPSEEK_API_KEY and DEEPSEEK_BASE_URL in the thesis .env')
        self.client = AsyncOpenAI(api_key=config['DEEPSEEK_API_KEY'], base_url=config['DEEPSEEK_BASE_URL'],
                                  max_retries=0, timeout=75)
        self.model = CLOUD_MODEL
        self.identity = f'deepseek:{self.client.base_url}:{self.model}'
        self.semaphore = asyncio.Semaphore(concurrency)
        self.retries = retries

    async def close(self):
        await self.client.close()

    async def complete(self, messages):
        from openai import APIConnectionError, APIStatusError

        overall = perf_counter()
        for attempt in range(self.retries + 1):
            try:
                async with self.semaphore:
                    start = perf_counter()
                    response = await self.client.chat.completions.create(
                        model=self.model, messages=messages, extra_body={'reasoning_effort': 'none'},
                        temperature=TEMPERATURE, max_tokens=MAX_TOKENS, response_format={'type': 'json_object'})
                    elapsed = perf_counter() - start
                choice = response.choices[0]
                usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
                return {'raw': choice.message.content or '', 'response_id': response.id,
                        'response_model': response.model, 'finish_reason': choice.finish_reason,
                        'latency_seconds': elapsed, 'elapsed_with_retries_seconds': perf_counter() - overall,
                        'wire_attempts': attempt + 1, 'usage': usage}
            except (APIConnectionError, APIStatusError) as error:
                status = getattr(error, 'status_code', None)
                if attempt == self.retries or (status is not None and status not in {408, 409, 429}
                                               and status < 500):
                    raise
                LOGGER.warning('DeepSeek transient error (%s) on attempt %d', status or type(error).__name__, attempt + 1)
                await asyncio.sleep(min(20, 2 ** attempt) + random.random())


class LocalMLXClient:
    def __init__(self):
        from huggingface_hub import snapshot_download
        from mlx_lm import load

        patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
        self.load_attempts = []
        for repo in LOCAL_MODELS:
            start = perf_counter()
            attempt = {'repository': repo}
            self.load_attempts.append(attempt)
            try:
                try:
                    path = snapshot_download(repo, local_files_only=True, allow_patterns=patterns)
                    attempt['weights_source'] = 'huggingface_cache'
                except Exception:
                    path = snapshot_download(repo, allow_patterns=patterns)
                    attempt['weights_source'] = 'downloaded'
                attempt['resolve_seconds'] = perf_counter() - start
                attempt['revision'] = Path(path).name
                start = perf_counter()
                self.weights, self.tokenizer = load(path)
                attempt['load_seconds'] = perf_counter() - start
                self.model = repo
                self.identity = f'mlx:{repo}@{attempt["revision"]}'
                break
            except Exception as error:
                attempt.update(error=f'{type(error).__name__}: {error}', failed_seconds=perf_counter() - start)
                LOGGER.warning('MLX load failed for %s: %s', repo, attempt['error'])
        else:
            raise RuntimeError(f'Both local Qwen checkpoints failed: {self.load_attempts}')

    async def complete(self, messages):
        # MLX generation is serial on a single local GPU and sends no prompts to a remote endpoint.
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        start = perf_counter()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chunks = []
        for last in stream_generate(self.weights, self.tokenizer, prompt, max_tokens=MAX_TOKENS,
                                    sampler=make_sampler(temp=TEMPERATURE)):
            chunks.append(last.text)
        return {'raw': ''.join(chunks), 'response_model': self.model, 'finish_reason': last.finish_reason,
                'wire_attempts': 1, 'latency_seconds': perf_counter() - start, 'generation_tps': last.generation_tps,
                'prompt_tps': last.prompt_tps, 'peak_memory_gb': last.peak_memory,
                'usage': {'prompt_tokens': last.prompt_tokens, 'completion_tokens': last.generation_tokens,
                          'total_tokens': last.prompt_tokens + last.generation_tokens}}


@dataclass
class ReportGenerator:
    client: DeepSeekClient | LocalMLXClient
    cache: JSONLCache
    schema_attempts: int = 3

    async def generate(self, group, evidence, *, case_key):
        if group not in GROUPS:
            raise ValueError(f'Unknown experiment group: {group}')
        # Separate G6 and G7 initial requests, with exactly the same prompt for each case.
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': json.dumps(evidence, ensure_ascii=False, separators=(',', ':'))}]
        verify = group in {'G4', 'G5', 'G7'}
        rounds = []
        for revision in range(3 if verify else 1):
            report, calls = None, []
            for attempt in range(self.schema_attempts):
                request = [self.client.identity, case_key, group, revision, attempt, TEMPERATURE, MAX_TOKENS, messages]
                key = sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()
                call = self.cache.items.get(key)
                cached = call is not None
                if not cached:
                    call = await self.client.complete(messages)
                    self.cache.put(key, call)
                try:
                    report = parse_report(call['raw'])
                    syntax_error = None
                except (ValueError, TypeError, OverflowError) as error:
                    syntax_error = str(error)
                calls.append({**call, 'resumed_from_cache': cached, 'schema_error': syntax_error})
                if report is not None:
                    break
            issues = verify_report(report, evidence, diagnosis_only=group == 'G4') if report is not None and verify else []
            rounds.append({'revision': revision, 'report': report, 'violations': issues, 'calls': calls})
            if report is None or not issues or revision == 2:
                break
            hints = list(dict.fromkeys(item['repair'] for item in issues))
            messages = messages + [{'role': 'assistant', 'content': json.dumps(report, ensure_ascii=False)},
                                   {'role': 'user', 'content': 'Return the corrected full JSON object. ' + ' '.join(hints)}]
        return {'report': report, 'rounds': rounds, 'verification_enabled': verify,
                'verified': (report is not None and not issues) if verify else None}
