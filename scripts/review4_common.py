"""Isolated A--J answer compatibility for new benchmarks; old scorers stay frozen.

Extension declared before any review4 model outcomes. Explicit answers take
precedence, including invalid ones. No gold or option text enters extraction.
"""
import re

from common import SYSTEM_PROMPT, prompt_for

LETTERS = 'ABCDEFGHIJ'


def choice(content):
    match = re.match(r'^\s*(?:\(([A-J])\)|\[([A-J])\]|([A-J])(?=\s*$|[.)/:;\-]))', content)
    return next((x for x in match.groups() if x), None) if match else None


def label_span(raw, span):
    match = re.match(r'\s*[\(\[]?([A-J])', raw)
    return (span[0] + match.start(1), span[0] + match.start(1) + 1) if choice(raw) and match else None


def boxed_answers(text):
    result = []
    for start in re.finditer(r'\\boxed\s*\{', text):
        lo, depth = start.end(), 1
        for end in range(lo, len(text)):
            depth += (text[end] == '{') - (text[end] == '}')
            if depth == 0:
                raw = text[lo:end]
                result.append((choice(raw), (lo, end), raw))
                break
    return result


def task_answers(text, answer_format='boxed'):
    if answer_format == 'answer_tag':
        tags = [(choice(m.group(1)), m.span(1), m.group(1))
                for m in re.finditer(r'<answer>\s*(.*?)\s*</answer>', text, re.S)]
        if tags:
            return tags
    return boxed_answers(text)


def semantic_answer(text, available):
    tags = list(re.finditer(r'<answer>\s*(.*?)\s*</answer>', text, re.S | re.I))
    if tags:
        answer = choice(tags[-1].group(1))
    else:
        boxes = boxed_answers(text)
        if boxes:
            answer = boxes[-1][0]
        else:
            clean = re.sub(r'<\|[^|]+\|>', '', text).replace('**', '').replace('__', '').replace('`', '')
            markers = list(re.finditer(r'(?i:\b(?:the\s+)?(?:(?:correct|best|final)\s+)?answer\s*(?:is\b\s*:?\s*|:\s*))[>\s]*[\(\[]?([A-J])(?=[\)\]\s.,:;]|$)', clean))
            last = clean.strip().splitlines()[-1] if clean.strip() else ''
            final = re.fullmatch(r'\s*[\(\[]?([A-J])[\)\].]?\s*', last)
            answer = markers[-1].group(1) if markers else final.group(1) if final else choice(clean)
    return answer if answer is not None and answer in available else None


def regrade(record, available):
    value = dict(record)
    value.setdefault('raw_format_final_answer', value['final_answer'])
    actual_exit = value.get('online_policy') is not None and value.get('exit_stage') in {'initial', 'intermediate'}
    if not actual_exit:
        value['final_answer'] = semantic_answer(value['text'], available)
    value['full_correct'] = value['final_answer'] == value['gold']
    value['scoring_version'] = 'review4_v1_available_A_to_J_explicit_markers'
    return value


def parser_selfcheck():
    cases = [('<answer>F</answer>', 'ABCDEF', 'F'), ('\\boxed{F}', 'ABCDEF', 'F'),
             ('The answer is F.', 'ABCDEF', 'F'), ('F', 'ABCDEF', 'F'),
             ('(F)', 'ABCDEF', 'F'), ('F. explanation', 'ABCDEF', 'F'),
             ('answer is a dog', 'ABCDEF', None), ('A dog ran.', 'ABCDEF', None),
             ('<think>F is plausible</think><answer>B</answer>', 'ABCDEF', 'B'),
             ('\\boxed{A} then \\boxed{F}', 'ABCDEF', 'F'),
             ('<answer>G</answer>', 'ABCDEF', None), ('<answer>invalid</answer> F', 'ABCDEF', None),
             ('\\boxed{invalid}\nF', 'ABCDEF', None), ('<answer>J</answer>', 'ABCDEFGHIJ', 'J'),
             ('Answer: f', 'ABCDEF', None), ('Final answer: F', 'ABCDEF', 'F'),
             ('\\boxed{\\frac{1}{2}}', 'ABCDEF', None), ('The answer is 6', 'ABCDEF', None),
             ('The correct answer is (E).', 'ABCDE', 'E'), ('<answer>F</answer>', 'ABCDE', None)]
    for text, available, expected in cases:
        assert semantic_answer(text, available) == expected, (text, available, expected)
    # Existing A--E contracts agree when no added label appears.
    from common import semantic_mcq_answers
    for text, available, expected in cases:
        if available == 'ABCDE':
            old = semantic_mcq_answers(text)
            assert (old[-1][0] if old else None) == expected
    return len(cases)


def runner_class():
    import torch
    from run_round1 import Runner, sync_time

    class GeneralRunner(Runner):
        def __init__(self, cfg):
            super().__init__(cfg)
            ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
            assert all(len(x) == 1 for x in ids)
            self.label_ids = torch.tensor([x[0] for x in ids], device='cuda')

        def branch(self, cache, suffix):
            start_len = cache.get_seq_length()
            ids = self.tokenizer.encode(suffix, add_special_tokens=False)
            started = sync_time()
            try:
                logits = self.forward_tokens(ids, cache).logits[0, -1].float()
                selected = torch.log_softmax(logits, -1)[self.label_ids[:self.n_options]]
                probs = selected.exp().cpu().tolist()
                normalized = torch.softmax(selected, -1).cpu().tolist()
                best = int(selected.argmax().item())
                order = sorted(range(self.n_options), key=lambda i: probs[i], reverse=True)
                return {'answer': LETTERS[best], 'raw_confidence': probs[best], 'option_probs': probs,
                        'normalized_option_probs': normalized, 'option_mass': sum(probs),
                        'margin': normalized[order[0]] - normalized[order[1]], 'rival': LETTERS[order[1]],
                        'valid': int(logits.argmax().item()) == int(self.label_ids[best].item()),
                        'unrestricted_next_token': self.tokenizer.decode([int(logits.argmax().item())]),
                        'input_tokens': len(ids), 'generated_tokens': 1, 'seconds': sync_time() - started}
            finally:
                cache.crop(start_len)
                assert cache.get_seq_length() == start_len
    return GeneralRunner
