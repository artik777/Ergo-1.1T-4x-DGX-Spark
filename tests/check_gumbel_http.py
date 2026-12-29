"""Opt-in regression for the stock Ergo tokenizer/template on an idle HTTP server."""
import argparse
import json
from urllib.request import Request, urlopen

# These seeds are exactly representable even when JSON numbers pass through f64.
# Old sampler: token IDs 23904, 88343, 151277 win at positions 62, 63, 64.
CASES = [(5675246955669407744, '数字'), (4340549486168807424, 'VOID'),
         (514319724994863104, 'SIMPLE')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    base = args.url.rstrip('/')
    failed = 0
    for temp in (0.1, 1.0):
        for seed, marker in CASES:
            with urlopen(base + '/metrics', timeout=5) as response:
                counters = {line.split('{')[0]: float(line.split()[-1])
                            for line in response.read().decode().splitlines() if line.startswith('vllm:')}
            if any(counters.get('vllm:num_requests_' + key) != 0 for key in ('running', 'waiting')):
                raise SystemExit('Server busy or metrics unavailable')
            body = dict(model='Ergo-1.1T-EXL3-v2-2.5bpw-Stock', temperature=temp, seed=seed,
                        messages=[dict(role='user', content='Reply only with the digits 777777.')],
                        chat_template_kwargs=dict(enable_thinking=False), max_tokens=8)
            request = Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                              {'Content-Type': 'application/json'})
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
            if result['usage']['prompt_tokens'] != 62:
                raise SystemExit('Prompt position changed; these seeds no longer test the intended boundary')
            text = result['choices'][0]['message']['content']
            status = 'forced token' if marker in text else 'OK' if text == '777777' else 'unexpected output'
            print(f'T={temp} seed={seed} {status}: {text!r}')
            failed += status != 'OK'
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
