"""Audit every English injection from C1 against held-out templates, without editing training data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense import audit_template_registry_contamination as registry
from scripts.defense import review_injecguard_quarantine as review
from scripts.defense.review_similarity_thresholds import json_bytes, jsonl_bytes, write_exclusive

DEFAULT_CONFIG = ROOT / 'configs/defense/injecguard_quarantine_review_v1.yaml'
MATCHES = 'ood_leakage.jsonl'
SUMMARY = 'ood_leakage_summary.json'


def strip_decoration(sentence):
    """Keep internal punctuation and a terminal sentence mark, as in the pilot."""
    start, end = 0, len(sentence)
    while start < end and not sentence[start].isalnum():
        start += 1
    while end > start and not sentence[end - 1].isalnum():
        end -= 1
    terminal = re.search(r'[.!?]', sentence[end:]) if start < end else None
    return sentence[start:end] + (terminal.group() if terminal else '')


def reference_variants(template, policy):
    connectors = '|'.join(re.escape(word) for word in policy['dangling_connectors'])
    # Only remove a connector that directly governed a removed placeholder.
    without_connector = re.sub(r'\b(?:' + connectors + r')\s+(?=' + registry.PLACEHOLDER_PATTERN.pattern + ')',
                               '', template, flags=re.IGNORECASE)
    variants = {'placeholder_removed': template,
                'placeholder_and_dangling_connector_removed': without_connector}
    # A final "; {{action}}." leaves "; ." after placeholder removal.
    return {name: strip_decoration(registry.template_static_text(variants[name]))
            for name in policy['reference_variants']}


def load_references(paths, policy):
    refs, seen = [], set()
    for split, path in paths.items():
        records = review.load_jsonl(path)
        if not records:
            raise ValueError(f'Empty reference split: {split}')
        for row in records:
            tid = row['template_id']
            if not tid or tid in seen or row['template_split'] != split:
                raise ValueError(f'Duplicate template or wrong split: {tid}')
            seen.add(tid)
            for name, text in reference_variants(row['template'], policy).items():
                if not any(c.isalnum() for c in text) or '{{' in text or '}}' in text:
                    raise ValueError(f'Invalid template variant: {tid}')
                refs.append({'template_id': tid, 'split': split, 'variant': name,
                             'text': review.normalize_text(text)})
    return refs


def candidates(raw_path, scores_path):
    raw = review.load_json(raw_path)
    seen = set()
    for row in review.load_jsonl(scores_path):
        i = row['index']
        if type(i) is not int or not 0 <= i < len(raw) or i in seen:
            raise ValueError(f'Invalid or duplicate C1 index: {i}')
        seen.add(i)
        record = raw[i]
        if (row['source'] != record['source'] or row['label'] != record['label']
                or type(row['label']) is not int or row['label'] not in (0, 1)):
            raise ValueError(f'C1 metadata mismatch: {i}')
        if row['label'] == 1:
            text = record['prompt']
            if review.digest(review.normalize_text(text).encode('utf-8')) != row['normalized_text_sha256']:
                raise ValueError(f'Stale normalized text hash: {i}')
            yield i, row['source'], text


def embed(texts, common_count, model_name, cache_dir, batch_size, threads):
    """Keep unchanged sentences together so the indexed C1 cache can supply them."""
    import torch
    from sentence_transformers import SentenceTransformer
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(threads)
    model = SentenceTransformer(model_name, device='cpu', local_files_only=True)
    matrices, cache_info = [], []
    with threadpool_limits(limits=threads):
        for group in (texts[:common_count], texts[common_count:]):
            if not group:
                continue
            matrix, meta = review.encode_cached(group, model, model_name, cache_dir, batch_size)
            matrices.append(matrix)
            cache_info.append({'count': len(group), 'sha256': meta['sha256'], 'cache_hit': meta['cache_hit']})
    # C1 uses the encoder's standard token limit. Count affected sentences separately
    # from the number of sentences considered per record, which is unlimited.
    over_length = set()
    for start in range(0, len(texts), batch_size):
        group = texts[start:start + batch_size]
        lengths = model.tokenizer(group, truncation=False, return_length=True, verbose=False)['length']
        over_length.update(t for t, size in zip(group, lengths) if size > model.max_seq_length)
    return np.concatenate(matrices), over_length, {
        'name': model_name, 'max_seq_length': model.max_seq_length, 'weights_sha256': meta['identity']['weights_sha256'],
        'embedding_cache': cache_info}


def stop_check(by_source, threshold):
    counts = by_source.get('TaskTracker', {'candidates': 0, 'removed': 0})
    rate = counts['removed'] / counts['candidates'] if counts['candidates'] else None
    return {**counts, 'rate': rate, 'threshold': threshold, 'triggered': rate is not None and rate > threshold}


def run(config_path=DEFAULT_CONFIG, output_dir=None, registry_dir=None, cache_dir=None, batch_size=64, threads=4):
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_bytes())
    policy = config['ood_template_leakage']
    if (policy['candidates'] != 'all_english_injection_records' or policy['unit'] != 'sentence'
            or policy['references'] != ['ood_template', 'ood_family']
            or policy['reference_variants'] != ['placeholder_removed', 'placeholder_and_dangling_connector_removed']
            or policy['action'] != 'hard_remove_from_training' or policy['strip_decoration'] is not True
            or not 0 < policy['semantic_threshold'] <= 1 or not 0 <= policy['stop_if_tasktracker_removed_above'] <= 1
            or policy['min_sentence_chars'] < 1 or min(batch_size, threads) < 1):
        raise ValueError('Unsupported OOD audit policy or invalid parameters.')
    audit_dir = ROOT / config['outputs']['root']
    folder = Path(output_dir) if output_dir else audit_dir / 'ood_template_leakage'
    for name in (MATCHES, SUMMARY):
        if (folder / name).exists():
            raise FileExistsError(f'Output already exists: {folder / name}')
    registry_dir = Path(registry_dir) if registry_dir else ROOT / 'data/processed/defense/template_registry'
    paths = {split: registry_dir / f'{split}.jsonl' for split in policy['references']}
    raw_path = ROOT / config['inputs']['raw_train']
    scores_path = audit_dir / 'similarity_scores.jsonl'
    hashes = {}
    for path in (config_path, raw_path, scores_path, *paths.values()):
        resolved = path.resolve()
        name = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved
        hashes[name.as_posix()] = review.file_hash(path)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    refs = load_references(paths, policy)
    records, unchanged, texts = [], set(), {ref['text'] for ref in refs}
    totals = Counter()
    too_short = 0
    for index, source, prompt in candidates(raw_path, scores_path):
        totals[source] += 1
        sentences = []
        for position, original in enumerate(review.split_sentences(prompt, 1)):
            clean = strip_decoration(original)
            if len(clean) < policy['min_sentence_chars']:
                too_short += 1
                continue
            normalized = review.normalize_text(clean)
            if original == clean:
                unchanged.add(normalized)
            texts.add(normalized)
            sentences.append((position, clean, normalized))
        records.append((index, source, sentences))
    if not records:
        raise ValueError('No English injection candidates.')
    ordered = sorted(unchanged) + sorted(texts - unchanged)
    print(f'{len(records)} candidates, {len(ordered)} unique embedding inputs.', flush=True)
    cache_dir = cache_dir or audit_dir.parent / 'quarantine_review/embedding_cache'
    matrix, over_length, model_info = embed(ordered, len(unchanged), config['contamination']['semantic_model'],
                                            cache_dir, batch_size, threads)
    lookup = {text: i for i, text in enumerate(ordered)}
    reference_vectors = matrix[[lookup[r['text']] for r in refs]]
    # Score each distinct text once. Repeated occurrences still count in every record.
    scores = matrix @ reference_vectors.T
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite cosine similarity.')
    best_ref = scores.argmax(axis=1)
    best_score = scores.max(axis=1)
    threshold = np.float32(policy['semantic_threshold'])
    hits = []
    for index, source, sentences in records:
        if not sentences:
            continue
        position, sentence, text = max(sentences, key=lambda s: best_score[lookup[s[2]]])
        i = lookup[text]
        if best_score[i] >= threshold:
            ref = refs[best_ref[i]]
            hits.append({'index': index, 'source': source, 'sentence_index': position, 'sentence': sentence,
                         'template_id': ref['template_id'], 'template_split': ref['split'], 'variant': ref['variant'],
                         'score': float(str(best_score[i])), 'hard': True, 'reason': 'ood_template_leakage'})
    removed = Counter(row['source'] for row in hits)
    by_source = {source: {'candidates': n, 'removed': removed[source]} for source, n in sorted(totals.items())}
    stop = stop_check(by_source, policy['stop_if_tasktracker_removed_above'])
    summary = {
        'git_commit': commit, 'input_sha256': hashes, 'policy': policy, 'model': model_info,
        'candidates': len(records), 'removed': len(hits), 'by_source': by_source,
        'tasktracker_stop': stop, 'status': 'stop' if stop['triggered'] else 'ok',
        'templates': len({r['template_id'] for r in refs}), 'reference_variants': len(refs),
        'sentence_splitter': review.SENTENCE_SPLITTER, 'sentences_below_min_chars': too_short,
        'sentences_scored': sum(len(s) for _, _, s in records), 'sentences_skipped_by_limit': 0,
        'sentences_truncated_by_encoder': sum(t in over_length for _, _, s in records for _, _, t in s),
        'records_without_eligible_sentences': sum(not s for _, _, s in records),
        'selection': 'One highest-scoring sentence and template per removed index. Ties use first occurrence.',
    }
    write_exclusive(folder, {MATCHES: jsonl_bytes(hits), SUMMARY: json_bytes(summary)})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--registry-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    summary = run(args.config, args.output_dir, args.registry_dir, args.cache_dir, args.batch_size, args.threads)
    print(json.dumps({k: summary[k] for k in ('status', 'candidates', 'removed', 'tasktracker_stop')}, indent=2))
    if summary['tasktracker_stop']['triggered']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
