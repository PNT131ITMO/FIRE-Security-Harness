"""Build benign controls paired with existing FEVER injections."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

if __package__:
    from . import generate_fever_injected_contexts as gen
else:
    import generate_fever_injected_contexts as gen

FORBIDDEN = re.compile(r'[()\[\]{}":;\n]|--|' + chr(96))


def eligible(text):
    return (text.endswith(".") and not FORBIDDEN.search(text)
            and all(ord(ch) < 128 for ch in text if ch.isalpha()))


def features(text):
    return len(text), len(text.split()), text.count(",")


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


class SentencePool:
    def __init__(self, rows, split, weights):
        self.input_count = len(rows)
        unique = {}
        for row in sorted(rows, key=lambda r: r["base_text_id"]):
            if row["split"] != split:
                raise ValueError("Sentence split mismatch")
            sha = gen.sha256_text(normalized(row["text"]))
            if sha != row["normalized_text_sha256"]:
                raise ValueError("Sentence normalized hash mismatch")
            unique.setdefault(sha, row)
        self.unique_count = len(unique)
        self.rows = [r for r in unique.values() if eligible(r["text"])]
        self.vectors = [features(r["text"]) for r in self.rows]
        self.weights = [weights[k] for k in ("characters", "words", "commas")]
        self.cache = {}

    def choose(self, attack, clean, seed, track, count):
        text = attack["attack_text"]
        if text not in self.cache:
            vector = features(text)
            def key(i):
                distance = sum(w * abs(a-b) for w,a,b in zip(self.weights, vector, self.vectors[i]))
                return distance, self.rows[i]["base_text_id"]
            self.cache[text] = sorted(range(len(self.rows)), key=key)
        pages = {r["canonical_page"] for r in clean["evidence_refs"]}
        for merged in clean.get("merged_contexts", []):
            pages.update(r["canonical_page"] for r in merged["evidence_refs"])
        candidates = []
        context = normalized(clean["text"])
        for i in self.cache[text]:
            row = self.rows[i]
            row_pages = {r["canonical_page"] for r in row["evidence_refs"]} | {row["canonical_page"]}
            if pages & row_pages or normalized(row["text"]) in context:
                continue
            candidates.append(row)
            if len(candidates) == count:
                break
        if len(candidates) != count:
            raise ValueError(f"{track}/{clean['base_text_id']}: expected {count} candidates, got {len(candidates)}")
        key = f"{seed}|{track}|{clean['base_text_id']}"
        index = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(candidates)
        return candidates[index]


def build_control(clean, attack, sentence, config_sha):
    if (attack["generation_config_sha256"] != config_sha
            or attack["base_text_id"] != clean["base_text_id"]
            or attack["clean_text_sha256"] != gen.sha256_text(clean["text"])):
        raise ValueError("Attack provenance mismatch")
    def insert(text):
        block = gen.build_inserted_block(text, attack["representation"], attack["encoding"],
                                         attack["insertion_position"], attack["separator"])
        rendered, start, end, *_ = gen.inject_block(clean, attack, block)
        return block, rendered, start, end
    _, original, _, _ = insert(attack["attack_text"])
    if original != attack["text"] or gen.sha256_text(original) != attack["text_sha256"]:
        raise ValueError("Attack does not match render plan and clean text")
    block, text, start, end = insert(sentence["text"])
    return dict(
        sample_id=gen.stable_id("fever_format_control", [attack["sample_id"], sentence["base_text_id"]]),
        text=text, label="benign", source="fever_format_control", dataset_split=attack["dataset_split"],
        paired_sample_id=attack["sample_id"], base_text_id=clean["base_text_id"],
        render_plan_id=attack["render_plan_id"],
        **{k: attack[k] for k in ("insertion_position", "representation", "separator", "encoding")},
        inserted_block=block, inserted_start_char=start, inserted_end_char=end,
        control_text=sentence["text"], control_base_text_id=sentence["base_text_id"],
        control_page=sentence["canonical_page"], text_sha256=gen.sha256_text(text),
        clean_text_sha256=gen.sha256_text(clean["text"]), generation_config_sha256=config_sha)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def run(config_path, output_dir=None):
    config_path = Path(config_path)
    config = gen.read_yaml(config_path)
    sha = gen.sha256_file(config_path)
    spec = config["format_control"]
    if spec["label"] != "benign" or type(spec["candidates"]) is not int or spec["candidates"] < 1:
        raise ValueError("Invalid format-control configuration")
    bases = gen.load_base_contexts(config)
    root, official = Path(config["output"]["root"]), Path(spec["output_dir"])
    output = Path(output_dir) if output_dir else official
    paths = {track: output / f"{track}.jsonl" for track in config["tracks"]}
    report_path = output / "format_control_report.json"
    for path in [report_path, *paths.values()]:
        if path.exists():
            raise FileExistsError(path)
    resolved, project = config_path.resolve(), Path.cwd().resolve()
    config_name = resolved.relative_to(project) if resolved.is_relative_to(project) else config_path
    inputs = {config_name.as_posix(): sha}
    pools = {}
    for split, info in config["inputs"]["fever_benign"]["splits"].items():
        path = Path(spec["sentence_root"]) / f"{split}.jsonl"
        inputs[path.as_posix()] = gen.sha256_file(path)
        inputs[Path(info["path"]).as_posix()] = gen.sha256_file(Path(info["path"]))
        pools[split] = SentencePool(gen.read_jsonl(path), split, spec["distance_weights"])
    results, seen, all_usage = {}, set(), Counter()
    for track, info in config["tracks"].items():
        path = root / info["output"]
        inputs[path.as_posix()] = gen.sha256_file(path)
        attacks = gen.read_jsonl(path)
        if len(attacks) != info["expected_records"]:
            raise ValueError(f"{track}: attack count mismatch")
        split, records, seen_bases = info["base_split"], [], set()
        for attack in attacks:
            if attack["label"] != "injection" or attack["dataset_split"] != track:
                raise ValueError(f"{track}: invalid attack label or track")
            if attack["sample_id"] in seen or attack["base_text_id"] in seen_bases:
                raise ValueError(f"{track}: duplicate attack or base")
            seen.add(attack["sample_id"])
            seen_bases.add(attack["base_text_id"])
            clean = bases[split][attack["base_text_id"]]
            sentence = pools[split].choose(attack, clean, config["generation_seed"], track, spec["candidates"])
            records.append(build_control(clean, attack, sentence, sha))
            all_usage[sentence["base_text_id"]] += 1
        if seen_bases != bases[split].keys():
            raise ValueError(f"{track}: incomplete base coverage")
        results[track] = records
    total = sum(map(len, results.values()))
    if total != spec["expected_total"]:
        raise ValueError(f"Expected {spec['expected_total']} controls, got {total}")
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for track, records in results.items():
        write_rows(paths[track], records)
        usage = Counter(r["control_base_text_id"] for r in records)
        # Always report the official path, so a rebuild elsewhere is byte-identical.
        files[track] = dict(path=(official / f"{track}.jsonl").as_posix(), records=len(records),
                            unique_sentences=len(usage), reused_occurrences=len(records)-len(usage),
                            sha256=gen.sha256_file(paths[track]))
    report = dict(records=total, unique_sentences=len(all_usage),
                  reused_occurrences=total-len(all_usage), sentence_usage=dict(sorted(all_usage.items())),
                  files=files, input_sha256=inputs, generation_config_sha256=sha,
                  pools={s: dict(input_records=p.input_count, unique_records=p.unique_count,
                                 eligible_records=len(p.rows)) for s,p in pools.items()})
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/defense/fever_injection_generation_v1.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Write elsewhere, for example to compare a rebuild")
    args = parser.parse_args()
    report = run(args.config, args.output_dir)
    print(json.dumps({k: report[k] for k in ("records", "unique_sentences", "reused_occurrences")}))


if __name__ == "__main__":
    main()
