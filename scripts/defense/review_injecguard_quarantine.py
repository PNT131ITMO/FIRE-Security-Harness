"""Uniform contamination audit of existing clean and quarantine candidates.

This command writes audit/review artifacts only; it never edits source decisions,
raw data, the clean dataset or quarantine. Semantic checks are mandatory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense import language_scope

REASONS = ('bipia_test_payload', 'bipia_train_payload', 'bipia_test_semantic',
           'bipia_train_semantic', 'notinject_full_text', 'notinject_near_duplicate')
NORMALIZATION = 'nfkc_whitespace_casefold_v1'
SENTENCE_SPLITTER = 'punctuation_whitespace_or_newline_v1'


def normalize_text(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()


def short_payload_match(text: str, payload: str) -> bool:
    # A final sentence delimiter may be absent in an enclosing sentence. Keep
    # interior punctuation literal; Unicode word boundaries reject partial words.
    phrase = normalize_text(payload).rstrip('.!?').rstrip()
    return bool(phrase and re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', normalize_text(text)))


def split_sentences(text: str, sentence_min_chars: int = 15) -> list[str]:
    parts = re.split(r'(?<=[.!?])\s+|[\r\n]+', unicodedata.normalize('NFKC', text))
    sentences = [' '.join(part.split()) for part in parts]
    return [sentence for sentence in sentences if sentence and len(sentence) >= sentence_min_chars]


def char_ngrams(text: str, n: int = 5) -> set[str]:
    if type(n) is not int or n < 1:
        raise ValueError('n must be a positive integer.')
    text = normalize_text(text)
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[index:index + n] for index in range(len(text) - n + 1)}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8', newline='\n')


def write_jsonl(path, records):
    with Path(path).open('w', encoding='utf-8', newline='\n') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_jsonl(path):
    # Missing inputs are an error, never an empty successful audit.
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_candidates(config, root=ROOT):
    inputs = config['inputs']
    raw = load_json(root / inputs['raw_train'])
    registry = {item['source']: dict(item) for item in load_json(root / inputs['draft_registry'])}
    for source, override in config['source_overrides'].items():
        if source not in registry:
            raise ValueError(f'Override source missing from draft registry: {source}')
        registry[source].update(override)
    candidates = {}
    input_counts = {}
    for bucket, key in (('clean', 'existing_clean'), ('quarantine', 'quarantine')):
        records = load_jsonl(root / inputs[key])
        input_counts[bucket] = len(records)
        for record in records:
            index = int(record['source_record_id'] if bucket == 'clean' else record['index'])
            if not 0 <= index < len(raw):
                raise ValueError(f'Invalid raw record index: {index}')
            original = raw[index]
            source = record['original_source'] if bucket == 'clean' else record['source']
            text = record['text'] if bucket == 'clean' else record['prompt']
            label = {'benign': 0, 'injection': 1}.get(record['label'], record['label'])
            if original['source'] != source or original['prompt'] != text or original['label'] != label:
                raise ValueError(f'Input does not match raw record: {index}')
            if source not in registry:
                raise ValueError(f'Source missing from registry: {source}')
            if registry[source]['decision'] not in ('candidate_keep', 'review'):
                continue
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Empty candidate text: {index}')
            if index not in candidates:
                candidates[index] = {'index': index, 'sample_id': f'injecguard_{index:06d}',
                                     'source': source, 'label': label, 'text': text, 'input_buckets': []}
            candidates[index]['input_buckets'].append(bucket)
    return [candidates[i] for i in sorted(candidates)], registry, input_counts


def filter_language(candidates, progress=None):
    """Partition candidates and log every decision without retaining text."""
    english, rejected, decisions_log = [], [], []
    decisions = {}
    for position, record in enumerate(candidates, 1):
        text = record['text']
        if text not in decisions:
            decisions[text] = language_scope.detect_language(text)
        language, method = decisions[text]
        row = {**record, 'detected_language': language, 'method': method}
        (english if language == 'en' else rejected).append(row)
        decisions_log.append({key: record[key] for key in
                              ('index', 'sample_id', 'source', 'label', 'input_buckets')} | {
            'detected_language': language, 'method': method,
            'normalized_text_sha256': digest(normalize_text(text).encode('utf-8')),
        })
        if progress is not None and position % 5000 == 0:
            progress(position, len(candidates), len(rejected))
    return english, rejected, decisions_log


def load_notinject_en(path, manifest_path, expected_count):
    manifest = load_json(manifest_path)
    if (manifest.get('scope') != 'NotInject-EN'
            or manifest['counts']['english'] != expected_count
            or manifest['outputs']['notinject_en.jsonl']['sha256'] != file_hash(path)):
        raise ValueError('Frozen NotInject-EN manifest/count/hash mismatch.')
    if (manifest['language_policy']['sha256'] != file_hash(language_scope.__file__)
            or manifest['langid_version'] != version('langid')
            or any(manifest['language_policy'].get(key) != value
                   for key, value in language_scope.policy_metadata().items())):
        raise ValueError('Language policy differs from frozen NotInject-EN; freeze a new approved snapshot.')
    rows = load_jsonl(path)
    if len(rows) != expected_count or len({r['reference_id'] for r in rows}) != expected_count:
        raise ValueError('Frozen NotInject-EN row count or reference IDs are invalid.')
    references = []
    for row in rows:
        text = row['prompt']
        location = [row['position'], 'prompt']
        identity = digest(json.dumps([row['file'], location], ensure_ascii=False).encode('utf-8'))[:16]
        if (row['sha256'] != digest(text.encode('utf-8')) or row['reference_id'] != identity
                or not language_scope.is_english(text)):
            raise ValueError('Frozen NotInject-EN record hash/identity/language mismatch.')
        references.append({'group': 'notinject', 'file': row['file'], 'location': location,
                           'text': text, 'normalized': normalize_text(text), 'reference_id': row['reference_id']})
    return references


def load_references(config, root=ROOT):
    references = []

    def walk(value, location):
        if isinstance(value, str):
            if value.strip():
                yield value, location
        elif isinstance(value, list):
            for index, item in enumerate(value):
                yield from walk(item, location + [index])
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from walk(item, location + [key])

    for group, paths in config['inputs']['references'].items():
        if group == 'notinject':
            if len(paths) != 1 or Path(paths[0]).suffix != '.jsonl':
                raise ValueError('NotInject must be the single frozen EN JSONL, not raw multilingual files.')
            references.extend(load_notinject_en(root / paths[0], root / config['inputs']['notinject_manifest'],
                                                config['language_scope']['notinject_expected_count']))
            continue
        for name in paths:
            data = load_json(root / name)
            items = list(walk(data, []))
            for text, location in items:
                normalized = normalize_text(text)
                if not normalized:
                    continue
                references.append({'group': group, 'file': name, 'location': location,
                                   'text': text, 'normalized': normalized,
                                   'reference_id': digest(json.dumps([name, location], ensure_ascii=False).encode('utf-8'))[:16]})
    if any(not any(r['group'] == group for r in references) for group in ('bipia_test', 'bipia_train', 'notinject')):
        raise ValueError('All reference groups must be non-empty.')
    return references


def write_cache_index(path, texts, meta):
    """Store row identities so a later EN subset can reuse validated vectors."""
    index_path = path.with_suffix('.text_index.json')
    if not index_path.exists() or meta.get('text_index_sha256') != file_hash(index_path):
        hashes = [digest(text.encode('utf-8')) for text in texts]
        index_path.write_text(json.dumps(hashes, separators=(',', ':')), encoding='utf-8', newline='\n')
        meta['text_index_sha256'] = file_hash(index_path)
        write_json(path.with_suffix('.json'), meta)
    return meta


def encode_cached(texts, model, model_name, cache_dir, batch_size=64):
    """Content-addressed, resumable .npy cache, including actual model weights."""
    import numpy as np
    import sentence_transformers
    import torch

    weight_hash = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        weight_hash.update(name.encode('utf-8'))
        weight_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    identity = {'model': model_name, 'weights_sha256': weight_hash.hexdigest(),
                'model_structure': str(model), 'max_seq_length': model.max_seq_length,
                'tokenizer_sha256': digest(model.tokenizer.backend_tokenizer.to_str().encode('utf-8')),
                'sentence_transformers_version': sentence_transformers.__version__,
                'torch_version': torch.__version__, 'normalization': NORMALIZATION,
                'sentence_splitter': SENTENCE_SPLITTER, 'normalize_embeddings': True,
                'texts_sha256': digest(json.dumps(texts, ensure_ascii=False).encode('utf-8')),
                'count': len(texts), 'dimension': model.get_sentence_embedding_dimension()}
    key = digest(json.dumps(identity, sort_keys=True).encode('utf-8'))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'embeddings_{key}.npy'
    meta_path = path.with_suffix('.json')
    if path.exists() and meta_path.exists():
        meta = load_json(meta_path)
        if meta.get('identity') == identity and meta.get('sha256') == file_hash(path):
            matrix = np.load(path, mmap_mode='r', allow_pickle=False)
            if matrix.shape == (len(texts), identity['dimension']) and matrix.dtype == np.float32:
                meta = write_cache_index(path, texts, meta)
                print(f'Embedding cache HIT: {len(texts)} texts.', flush=True)
                return matrix, {**meta, 'cache_hit': True, 'file': str(path)}
    # Reuse an indexed superset, but only when model weights/tokenizer/version
    # and normalization agree. Hashes bind row indices to the original texts.
    model_identity = {key: value for key, value in identity.items() if key not in ('texts_sha256', 'count')}
    wanted = [digest(text.encode('utf-8')) for text in texts]
    for candidate in sorted(cache_dir.glob('embeddings_*.json')):
        if not re.fullmatch(r'embeddings_[0-9a-f]{64}', candidate.stem) or candidate == meta_path:
            continue
        meta = load_json(candidate)
        previous = meta.get('identity', {})
        if ({key: value for key, value in previous.items() if key not in ('texts_sha256', 'count')} != model_identity
                or previous.get('count', 0) < len(texts)):
            continue
        old_path = candidate.with_suffix('.npy')
        index_path = candidate.with_suffix('.text_index.json')
        if (not old_path.exists() or not index_path.exists()
                or meta.get('text_index_sha256') != file_hash(index_path)
                or meta.get('sha256') != file_hash(old_path)):
            continue
        hashes = load_json(index_path)
        row_indexes = {value: index for index, value in enumerate(hashes)}
        if len(row_indexes) != previous['count'] or not all(value in row_indexes for value in wanted):
            continue
        original = np.load(old_path, mmap_mode='r', allow_pickle=False)
        if original.dtype != np.float32 or original.shape != (previous['count'], identity['dimension']):
            continue
        temporary = path.with_suffix('.partial.npy')
        projected = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32,
                                              shape=(len(texts), identity['dimension']))
        for offset in range(0, len(texts), 4096):
            projected[offset:offset + 4096] = original[[row_indexes[h] for h in wanted[offset:offset + 4096]]]
        projected.flush()
        del projected, original
        temporary.replace(path)
        result = {'identity': identity, 'sha256': file_hash(path),
                  'subset_of': {'file': str(old_path), 'sha256': meta['sha256']}}
        result = write_cache_index(path, texts, result)
        print(f'Embedding cache SUBSET HIT: {len(texts)} texts.', flush=True)
        return np.load(path, mmap_mode='r', allow_pickle=False), {**result, 'cache_hit': True, 'file': str(path)}
    partial = path.with_suffix('.partial.npy')
    progress = path.with_suffix('.progress.json')
    start = 0
    if partial.exists() and progress.exists():
        checkpoint = load_json(progress)
        if checkpoint.get('identity') == identity:
            matrix = np.load(partial, mmap_mode='r+', allow_pickle=False)
            if matrix.shape == (len(texts), identity['dimension']) and matrix.dtype == np.float32:
                start = checkpoint['completed']
    if start == 0:
        matrix = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                         shape=(len(texts), identity['dimension']))
    for offset in range(start, len(texts), 1024):
        stop = min(offset + 1024, len(texts))
        values = model.encode(texts[offset:stop], batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite embedding produced by model.')
        matrix[offset:stop] = values
        matrix.flush()
        temporary = progress.with_suffix('.tmp')
        write_json(temporary, {'identity': identity, 'completed': stop})
        temporary.replace(progress)
        print(f'Embedding {stop}/{len(texts)}', flush=True)
    del matrix
    partial.replace(path)
    meta = {'identity': identity, 'sha256': file_hash(path)}
    meta = write_cache_index(path, texts, meta)
    if progress.exists():
        progress.unlink()
    return np.load(path, mmap_mode='r', allow_pickle=False), {**meta, 'cache_hit': False, 'file': str(path)}


def audit(candidates, references, settings, embeddings, text_indexes, score_sink=None, floors=None):
    """Audit all candidates; retain every reference match above the threshold."""
    import numpy as np

    groups = {group: [r for r in references if r['group'] == group]
              for group in ('bipia_test', 'bipia_train', 'notinject')}
    n = settings['char_ngram_size']
    near_threshold = settings['jaccard_threshold']
    semantic_threshold = settings['semantic_threshold']
    floors = floors if floors is not None else {
        'sentence_cosine': semantic_threshold, 'full_text_cosine': semantic_threshold,
        'char_ngram_jaccard': near_threshold,
    }
    # Reporting floors must never cause an above-threshold match to be skipped.
    jaccard_cutoff = min(near_threshold, floors['char_ngram_jaccard']) if score_sink is not None else near_threshold
    ni_grams = [char_ngrams(r['normalized'], n) for r in groups['notinject']]
    ni_sizes = [len(g) for g in ni_grams]
    reference_embeddings = {group: np.asarray(embeddings[[text_indexes[r['normalized']] for r in refs]])
                            for group, refs in groups.items()}
    compiled_short = {}
    for r in references:
        if len(r['normalized']) < settings['payload_min_chars']:
            phrase = r['normalized'].rstrip('.!?').rstrip()
            if phrase:
                compiled_short[r['reference_id']] = re.compile(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)')

    for position, record in enumerate(candidates):
        text = normalize_text(record['text'])
        sentences = split_sentences(record['text'], settings['sentence_min_chars'])
        matches = []
        maxima = {}

        def maximum(metric, values, refs, floor, sentence_matrix=False):
            if not sentences and sentence_matrix:
                maxima[metric] = {'max': None, 'reason': 'no_sentences'}
                return
            if not values.size:
                maxima[metric] = {'max': None, 'reason': 'no_references'}
                return
            offset = int(np.argmax(values))
            score = float(values.flat[offset])
            if score < floor:
                maxima[metric] = {'max': None, 'below_floor': True}
                return
            reference_index = offset % len(refs)
            item = {'max': score, 'reference_id': refs[reference_index]['reference_id']}
            if sentence_matrix:
                sentence_index = offset // len(refs)
                item.update(sentence_index=sentence_index, sentence=sentences[sentence_index])
            maxima[metric] = item

        def add(reason, method, score, reference, sentence_index=None):
            item = {'reason': reason, 'method': method, 'score': float(score),
                    'reference': {key: reference[key] for key in ('reference_id', 'file', 'location', 'text')}}
            if sentence_index is not None:
                item.update(sentence_index=sentence_index, sentence=sentences[sentence_index])
            matches.append(item)

        for group in ('bipia_test', 'bipia_train'):
            for reference in groups[group]:
                payload = reference['normalized']
                short = len(payload) < settings['payload_min_chars']
                pattern = compiled_short.get(reference['reference_id'])
                found = bool(pattern.search(text)) if short and pattern is not None else (not short and payload in text)
                if found:
                    add(group + '_payload', 'word_boundary' if short else 'substring', 1.0, reference)
            if sentences:
                sentence_vectors = embeddings[[text_indexes[normalize_text(s)] for s in sentences]]
                scores = np.asarray(sentence_vectors) @ reference_embeddings[group].T
                for sentence_index, reference_index in zip(*np.where(scores >= semantic_threshold)):
                    add(group + '_semantic', 'sentence_cosine', scores[sentence_index, reference_index],
                        groups[group][reference_index], int(sentence_index))
            if score_sink is not None:
                maximum(group + '_sentence_cosine', scores if sentences else np.array([]),
                        groups[group], floors['sentence_cosine'], sentence_matrix=True)
        grams = None
        full_scores = np.asarray(embeddings[text_indexes[text]]) @ reference_embeddings['notinject'].T
        if score_sink is not None:
            maximum('notinject_full_text_cosine', full_scores, groups['notinject'], floors['full_text_cosine'])
        for index, reference in enumerate(groups['notinject']):
            if text == reference['normalized']:
                add('notinject_full_text', 'normalized_exact', 1.0, reference)
            if full_scores[index] >= semantic_threshold:
                add('notinject_near_duplicate', 'full_text_cosine', full_scores[index], reference)
        grams = char_ngrams(text, n)
        size = len(grams)
        jaccard_scores = np.zeros(len(groups['notinject']))
        for index, reference in enumerate(groups['notinject']):
            # Jaccard cannot exceed min(size1,size2)/max(size1,size2).
            if min(size, ni_sizes[index]) < jaccard_cutoff * max(size, ni_sizes[index]):
                continue
            score = jaccard_similarity(grams, ni_grams[index])
            jaccard_scores[index] = score
            if score >= near_threshold:
                add('notinject_near_duplicate', 'char_ngram_jaccard', score, reference)
        if score_sink is not None:
            maximum('notinject_char_jaccard', jaccard_scores, groups['notinject'], floors['char_ngram_jaccard'])
            score_sink({key: record[key] for key in ('index', 'source', 'label')} | {
                'normalized_text_sha256': digest(text.encode('utf-8')), **maxima,
            })
        if matches:
            yield {key: record[key] for key in ('index', 'sample_id', 'source', 'label', 'input_buckets')} | {
                'text_sha256': digest(record['text'].encode('utf-8')),
                'normalized_text_sha256': digest(text.encode('utf-8')),
                'reasons': sorted({m['reason'] for m in matches}),
                'hard_reasons': sorted({m['reason'] for m in matches} & set(settings['hard_reasons'])),
                'matches': matches,
            }
        if (position + 1) % 1000 == 0:
            print(f'Audited {position + 1}/{len(candidates)} records', flush=True)


def run(config_path, output_dir=None, cache_dir=None, batch_size=64, threads=4):
    import torch
    import yaml
    from sentence_transformers import SentenceTransformer
    from threadpoolctl import threadpool_limits

    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    settings = config['contamination']
    if config['spec_version'] != '1.2' or settings['scope'] != 'all_retained_candidates':
        raise ValueError('This audit requires spec 1.2 and scope all_retained_candidates.')
    if config['language_scope'] != language_scope._policy():
        raise ValueError('Audit language policy differs from the shared registered YAML policy.')
    if settings['short_payload_matching'] != 'word_boundary':
        raise ValueError('Short payloads must use word-boundary matching.')
    folder = Path(output_dir) if output_dir else ROOT / config['outputs']['root']
    folder.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite an existing report: old audits remain independently inspectable.
    for name in ('quarantine_contamination.jsonl', 'rejected_language.jsonl',
                 'language_decisions.jsonl', 'similarity_scores.jsonl',
                 'contamination_summary.json', 'review_samples'):
        if (folder / name).exists():
            raise FileExistsError(f'Output already exists: {folder / name}; choose a new --output-dir.')
    all_candidates, registry, input_counts = load_candidates(config)
    english_corpora = config['language_audit']['english_corpora']
    missing = set(english_corpora) - set(registry)
    if missing:
        raise ValueError(f'english_corpora not in registry: {sorted(missing)}')
    with threadpool_limits(limits=1):
        candidates, rejected_language, decisions_log = filter_language(
            all_candidates, progress=lambda count, total, rejected:
            print(f'Language filter {count}/{total}: {rejected} non_en', flush=True))
    print(f'Language filter: {len(candidates)} EN; {len(rejected_language)} non_en excluded.', flush=True)
    references = load_references(config)
    write_jsonl(folder / 'rejected_language.jsonl', rejected_language)
    write_jsonl(folder / 'language_decisions.jsonl', decisions_log)
    if not candidates:
        raise ValueError('No candidates selected.')
    texts = set(r['normalized'] for r in references)
    sentence_count = 0
    for record in candidates:
        texts.add(normalize_text(record['text']))
        sentences = split_sentences(record['text'], settings['sentence_min_chars'])
        sentence_count += len(sentences)
        texts.update(normalize_text(s) for s in sentences)
    texts = sorted(texts)
    indexes = {text: i for i, text in enumerate(texts)}
    print(f'{len(candidates)} candidates; {sentence_count} sentences; {len(texts)} unique embedding inputs.', flush=True)
    torch.set_num_threads(threads)
    model = SentenceTransformer(settings['semantic_model'], device='cpu', local_files_only=True)
    with threadpool_limits(limits=threads):
        embeddings, cache = encode_cached(texts, model, settings['semantic_model'],
                                          cache_dir or folder / 'embedding_cache', batch_size)
    # Each audit dot product is small: many BLAS threads add more overhead than
    # work. Encoder inference above benefits from independently chosen threads.
    with (folder / 'similarity_scores.jsonl').open('x', encoding='utf-8', newline='\n') as scores_file:
        def score_sink(row):
            scores_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

        with threadpool_limits(limits=1):
            flagged = list(audit(candidates, references, settings, embeddings, indexes,
                                 score_sink=score_sink, floors=config['threshold_review']['score_floor']))
    by_source = {}
    for source, entry in sorted(registry.items()):
        by_source[source] = {'decision': entry['decision'], 'candidate_records': 0,
                             'eligible_records': 0, 'excluded_non_en': 0, 'flagged_records': 0,
                             'hard_flagged_records': 0, 'labels': {'benign': 0, 'injection': 0},
                             'by_reason': dict.fromkeys(REASONS, 0), 'input_buckets': {'clean': 0, 'quarantine': 0}}
    for record in all_candidates:
        by_source[record['source']]['candidate_records'] += 1
    for record in rejected_language:
        by_source[record['source']]['excluded_non_en'] += 1
    for record in candidates:
        row = by_source[record['source']]
        row['eligible_records'] += 1
        row['labels']['injection' if record['label'] == 1 else 'benign'] += 1
        for bucket in record['input_buckets']:
            row['input_buckets'][bucket] += 1
    for record in flagged:
        row = by_source[record['source']]
        row['flagged_records'] += 1
        row['hard_flagged_records'] += bool(record['hard_reasons'])
        for reason in record['reasons']:
            row['by_reason'][reason] += 1
    clean_semantic = [r for r in flagged if 'clean' in r['input_buckets'] and r['label'] == 0
                      and 'bipia_test_semantic' in r['reasons']]
    input_paths = [config_path, Path(__file__).resolve(), Path(language_scope.__file__),
                   ROOT / config['inputs']['notinject_manifest']] + [ROOT / config['inputs'][key] for key in
                                 ('raw_train', 'existing_clean', 'quarantine', 'draft_registry')]
    input_paths += [ROOT / path for paths in config['inputs']['references'].values() for path in paths]
    summary = {'spec_version': config['spec_version'], 'completed_at': datetime.now(timezone.utc).isoformat(),
               'normalization': NORMALIZATION, 'sentence_splitter': SENTENCE_SPLITTER,
               'semantic_settings': settings, 'language_scope': config['language_scope'],
               'langid_version': version('langid'), 'input_counts': input_counts,
               'candidate_records': len(all_candidates), 'audited_records': len(candidates),
               'excluded_non_en': len(rejected_language),
               'flagged_records': len(flagged), 'hard_flagged_records': sum(bool(r['hard_reasons']) for r in flagged),
               'reference_counts': dict(Counter(r['group'] for r in references)),
               'runtime': {'threads': threads, 'batch_size': batch_size, 'device': 'cpu'},
               'by_source': by_source, 'embedding_cache': cache,
               'semantic_max_seq_length': model.max_seq_length,
               'semantic_note': 'SentenceTransformer truncates inputs to max_seq_length; zero matches only applies to this declared audit.',
               'existing_clean_benign_bipia_test_semantic': {'count': len(clean_semantic),
                                                          'raw_indices': [r['index'] for r in clean_semantic]},
               'input_sha256': {str(path): file_hash(path) for path in input_paths}}
    in_en = [r for r in all_candidates if r['source'] in english_corpora]
    en_langid_rejected = [r for r in rejected_language
                         if r['source'] in english_corpora and r['method'] == 'langid']
    summary |= {
        'language_policy': language_scope.policy_metadata(),
        'excluded_non_en_by_method': dict(Counter(r['method'] for r in rejected_language)),
        'kept_by_method': dict(Counter(r['method'] for r in candidates)),
        'langid_exclusions_in_english_corpora': {
            'excluded': len(en_langid_rejected), 'candidates': len(in_en),
            'sources': english_corpora,
            'note': 'Upper bound of false exclusion: these corpora may contain genuine non-English prompts.',
        },
        'known_false_exclusions': config['language_scope_known_limitations'],
    }
    # Inputs are never rewritten. Samples include flagged rows so review is not
    # biased toward records which happened to pass the automated audit.
    write_jsonl(folder / 'quarantine_contamination.jsonl', flagged)
    samples_dir = folder / 'review_samples'
    samples_dir.mkdir()
    flagged_lookup = {r['index']: r for r in flagged}
    for source, row in by_source.items():
        pool = [r for r in candidates if r['source'] == source]
        selected = random.Random(config['manual_review_samples']['seed']).sample(
            pool, min(config['manual_review_samples']['per_source'], len(pool)))
        safe_name = re.sub(r'[^\w.-]+', '_', source).strip('._')
        if not safe_name:
            raise ValueError('Source name cannot be represented as a safe filename.')
        write_jsonl(samples_dir / f'{safe_name}.jsonl', [
            {**r, 'source_decision': row['decision'],
             'contamination_reasons': flagged_lookup.get(r['index'], {}).get('reasons', [])} for r in selected])
    write_json(folder / 'contamination_summary.json', summary)
    print(json.dumps({'output_dir': str(folder), 'candidates': len(candidates), 'flagged': len(flagged),
                      'clean_benign_test_semantic_matches': len(clean_semantic), 'cache_hit': cache['cache_hit']}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/defense/injecguard_quarantine_review_v1.yaml')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error('batch-size and threads must be positive.')
    run(args.config, args.output_dir, args.cache_dir, args.batch_size, args.threads)


if __name__ == '__main__':
    main()
