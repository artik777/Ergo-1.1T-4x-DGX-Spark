"""Single-client SSE decode comparison. Run on the head: python3 tests/bench_decode_matrix.py MODEL_ID > results.jsonl

No lifecycle operations. Code is generated as text, never executed. Use an idle server.
"""
import argparse
import hashlib
import json
import time
from urllib.request import Request, urlopen

BASE = 'http://127.0.0.1:8000/'
LANGS = ['Python', 'PHP', 'JavaScript', 'TypeScript', 'Go', 'Java', 'C#', 'Rust', 'C',
         'C++', 'Swift', 'Kotlin', 'Ruby', 'SQL', 'Bash', 'Dart', 'Scala', 'Lua', 'R', 'Julia']
ROWS = [{'id': i, 'name': f'item-{i}', 'active': i % 2 == 0} for i in range(1, 9)]


def cases():
    yield 'Prose EN', 'Write an original 900-word short story in English about a lighthouse keeper who sees a lost ship in the fog. Include dialogue. No preface.', 256
    yield 'Prose RU', 'Напиши оригинальный рассказ на русском языке на 900 слов о смотрителе маяка, который заметил в тумане потерявшийся корабль. Добавь диалоги. Без предисловия.', 256
    yield 'JSON', ('Return only a compact JSON array of 8 objects, no Markdown. Each has exactly three fields in order: id (integers 1 through 8 in order), name (item- followed by the decimal id), active (true for even ids, false for odd ids).'), 512
    for lang in LANGS:
        extra = {'PHP': ' Use PDO and SQLite prepared statements.', 'SQL': ' Use PostgreSQL with table definitions, indexes and sample inserts.'}.get(lang, '')
        yield lang, (f'Write only {lang} source code, no Markdown. Implement a small inventory tracker in {lang} with add, update, sell, lookup, sorting by SKU, low-stock report, validation, and detailed examples and tests.' + extra), 256


def get(path):
    with urlopen(BASE + path, timeout=5) as response:
        return response.read().decode()


def sample(model, tag, prompt, limit):
    counters = {line.split('{')[0]: float(line.split()[-1]) for line in get('metrics').splitlines() if line.startswith('vllm:')}
    if any(counters.get('vllm:num_requests_' + key) != 0 for key in ('running', 'waiting')):
        raise RuntimeError('server not idle')
    body = dict(model=model, messages=[dict(role='user', content=prompt)], max_tokens=limit,
                stream=True, stream_options={'include_usage': True}, seed=42, temperature=0.0,
                chat_template_kwargs={'enable_thinking': False})
    req = Request(BASE + 'v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    first = usage = stop = None
    parts = []
    start = time.monotonic()
    with urlopen(req, timeout=90) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            usage = event.get('usage') or usage
            for choice in event['choices']:
                text = choice.get('delta', {}).get('content') or ''
                if text and first is None:
                    first = time.monotonic()
                parts.append(text)
                stop = choice.get('finish_reason') or stop
    end = time.monotonic()
    if not usage or not first or not stop or event['model'] != model:
        raise RuntimeError('incomplete stream or unexpected model')
    text = ''.join(parts)
    n = usage['completion_tokens']
    result = dict(tag=tag, model=model, prompt=usage['prompt_tokens'], gen=n, stop=stop,
                  ttft=round(first-start, 4), seconds=round(end-first, 5), dec=round((n-1)/(end-first), 2),
                  sha=hashlib.sha256(text.encode()).hexdigest(), text=text)
    if tag == 'JSON':
        try:
            rows = json.loads(text)
            result['valid'] = json.dumps(rows, sort_keys=True) == json.dumps(ROWS, sort_keys=True)
        except ValueError:
            result['valid'] = False
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    args = parser.parse_args()
    if json.loads(get('v1/models'))['data'][0]['id'] != args.model:
        raise SystemExit('wrong model')
    sample(args.model, 'warmup', 'Return the word ready.', 8)
    for case in cases():
        print(json.dumps(sample(args.model, *case), ensure_ascii=False), flush=True)
