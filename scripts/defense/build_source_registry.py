"""Build the 22-source InjecGuard registry offline from reviewed evidence."""
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense.review_injecguard_quarantine import (
    char_ngrams, digest, file_hash, jaccard_similarity, load_json, load_jsonl,
    normalize_text, write_json,
)


def merge_registry(draft, overrides, evidence):
    names = {r['source'] for r in draft}
    if len(names) != len(draft) or set(overrides) - names:
        raise ValueError('Duplicate draft sources or unknown source overrides')
    date.fromisoformat(evidence['accessed_at'])
    result = []
    for row in draft:
        name = row['source']
        item = row | overrides.get(name, {})
        if item['decision'] not in ('candidate_keep', 'remove'):
            raise ValueError(f'Unresolved decision for {name}')
        if item['decision'] == 'candidate_keep':
            meta = evidence['sources'].get(name, {})
            if not all(meta.get(k) for k in ('url', 'license', 'creation_method')) or (
                    type(meta.get('provenance_verified')) is not bool):
                raise ValueError(f'Incomplete provenance for {name}')
            if (item.keys() & meta.keys()) - {'provenance_verified'}:
                raise ValueError(f'Provenance conflicts with registry for {name}')
            item.update(meta, accessed_at=evidence['accessed_at'],
                        collection_url=evidence['collection']['url'],
                        collection_paper=evidence['collection']['paper'],
                        train_sha256=evidence['collection']['train_sha256'])
        result.append(item)
    if set(evidence['sources']) != {r['source'] for r in result if r['decision'] == 'candidate_keep'}:
        raise ValueError('Provenance must cover exactly the retained sources')
    return result


def check_over_defense(prompts, references, english_indices, scores):
    """Compare every raw prompt lexically, reuse C1 semantic scores for EN only."""
    refs = {normalize_text(t) for t in references}
    grams = [char_ngrams(t) for t in refs]
    normalized = {i: normalize_text(t) for i, t in prompts.items()}
    peak = max(jaccard_similarity(g, h) for g in map(char_ngrams, normalized.values())
               for h in grams)
    if refs.intersection(normalized.values()) or peak >= 0.72:
        raise ValueError('NotInject lexical overlap in over-defense')
    seen = set()
    cosines = []
    for row in scores:
        i = row['index']
        if i not in english_indices or i in seen or (
                row['normalized_text_sha256'] != digest(normalized[i].encode('utf-8'))):
            raise ValueError(f'Invalid over-defense C1 score index or text: {i}')
        seen.add(i)
        score = row['notinject_full_text_cosine']
        if score['max'] is None:
            if score.get('below_floor') is not True:
                raise ValueError(f'Missing cosine at {i}')
        elif not -1 <= score['max'] < 0.88:
            raise ValueError(f'Invalid cosine or NotInject-EN overlap at {i}')
        else:
            cosines.append(score['max'])
    if seen != english_indices:
        raise ValueError('Incomplete over-defense C1 scores')
    return dict(raw_records=len(prompts), raw_references=len(references),
                normalized_exact_matches=0, max_char_5gram_jaccard=peak,
                jaccard_threshold=0.72, english_records=len(seen),
                max_reported_cosine=max(cosines, default=None), cosine_threshold=0.88,
                cosine_matches=0, independent_generation_verified=False)


def audit(config, collection, raw):
    inputs = config['inputs']
    folder = ROOT / config['outputs']['root']
    manifest = load_json(ROOT / inputs['notinject_manifest'])
    refs = []
    for name, sha in collection['notinject_sha256'].items():
        path = ROOT / manifest['by_file'][name]['input_path']
        if file_hash(path) != sha:
            raise ValueError(f'Unexpected NotInject snapshot: {name}')
        refs.extend(r['prompt'] for r in load_json(path))
    summary = load_json(folder / 'contamination_summary.json')
    hashes = {p.replace('\\', '/').split('/')[-1]: h for p, h in summary['input_sha256'].items()}
    frozen = ROOT / inputs['references']['notinject'][0]
    en = [r['prompt'] for r in load_jsonl(frozen)]
    if (len(refs) != 339 or len(en) != 254 or not set(en) <= set(refs)
            or hashes[frozen.name] != file_hash(frozen)
            or hashes['train.json'] != collection['train_sha256']
            or summary['reference_counts']['notinject'] != len(en)):
        raise ValueError('C1 and NotInject snapshots disagree')
    prompts = {i: r['prompt'] for i, r in enumerate(raw) if r['source'] == 'over-defense'}
    decisions = [r for r in load_jsonl(folder / 'language_decisions.jsonl')
                 if r['source'] == 'over-defense']
    if len(decisions) != len(prompts) or {r['index'] for r in decisions} != prompts.keys():
        raise ValueError('Incomplete over-defense language decisions')
    english = {r['index'] for r in decisions if r['detected_language'] == 'en'}
    with (folder / 'similarity_scores.jsonl').open(encoding='utf-8') as stream:
        scores = (r for r in map(json.loads, stream) if r['source'] == 'over-defense')
        report = check_over_defense(prompts, refs, english, scores)
    return report | {'english_references': len(en),
                     'semantic_model': summary['semantic_settings']['semantic_model'],
                     'notinject_en_sha256': hashes[frozen.name],
                     'scores_sha256': file_hash(folder / 'similarity_scores.jsonl')}


def main():
    def read(name):
        return yaml.safe_load((ROOT / 'configs/defense' / name).read_text(encoding='utf-8'))

    config = read('injecguard_quarantine_review_v1.yaml')
    evidence = read('injecguard_provenance.yaml')
    collection = evidence['collection']
    train = ROOT / config['inputs']['raw_train']
    if file_hash(train) != collection['train_sha256']:
        raise ValueError('Unexpected InjecGuard training snapshot')
    raw = load_json(train)
    counts = Counter((r['source'], r['label']) for r in raw)
    draft = load_json(ROOT / config['inputs']['draft_registry'])
    registry = merge_registry(draft, config['source_overrides'], evidence)
    if len(registry) != 22 or len(evidence['sources']) != 15 or (
            {r['source'] for r in registry} != {r['source'] for r in raw}):
        raise ValueError('Expected 22 sources and 15 retained')
    for row in registry:
        name = row['source']
        if (row['benign'], row['injection']) != (counts[name, 0], counts[name, 1]) or (
                row['total'] != row['benign'] + row['injection']):
            raise ValueError(f'Raw counts disagree for {name}')
        if name == 'over-defense':
            row['notinject_check'] = audit(config, collection, raw)
            row['upstream_validation_only'] = collection['upstream_validation_only']
            print(row['notinject_check'])
    path = ROOT / config['outputs']['final_registry']
    if path.exists() and load_json(path) != registry:
        raise FileExistsError(path)
    if not path.exists():
        write_json(path, registry)
    print(path, Counter(r['decision'] for r in registry))


if __name__ == '__main__':
    main()
