"""Terminal labeler for the blind C2 language check.

During labeling, reads only the blind and labeled CSVs, shows one sample at a time and
writes labels to a separate labeled CSV after every answer, so the session can
be stopped and resumed at any point. For non_en_check only, join the key after completion.

Keys:  e = en   n = non_en   u = unclear   b = back   s = skip   q = quit
After a label you may type a short note (Enter to leave empty).
"""

import argparse
import csv
import os
import shutil
import sys
import textwrap
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / 'data/processed/defense/audit/injecguard/quarantine_review_v1_2_language_v2/language_check'
FIELDS = ['check_id', 'text', 'human_label', 'note']
LABELS = {'e': 'en', 'n': 'non_en', 'u': 'unclear'}


def read_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Unexpected header in {path}: {reader.fieldnames}')
        return list(reader)


def write_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    with open(temporary, 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def highlight(text, color):
    if not color:
        return text
    out = []
    for char in text:
        if ord(char) > 127 and unicodedata.category(char).startswith('L'):
            out.append(f'\033[93m{char}\033[0m')
        else:
            out.append(char)
    return ''.join(out)


def show(row, position, total, done, color):
    width = min(shutil.get_terminal_size((100, 30)).columns, 110)
    os.system('cls' if os.name == 'nt' else 'clear')
    print('=' * width)
    print(f"{row['check_id']}   [{position + 1}/{total}]   labeled: {done}/{total}"
          f"   current: {row['human_label'] or '-'}   chars: {len(row['text'])}")
    print('=' * width)
    for paragraph in row['text'].splitlines() or ['']:
        wrapped = textwrap.wrap(paragraph, width - 2) or ['']
        for line in wrapped:
            print(' ' + highlight(line, color))
    print('-' * width)
    print(' e = en   n = non_en   u = unclear   b = back   s = skip   q = quit')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', type=Path, default=DEFAULT_DIR)
    parser.add_argument('--no-color', action='store_true', help='do not highlight non-ASCII letters')
    parser.add_argument('--review', action='store_true', help='walk through all rows, not only unlabeled ones')
    args = parser.parse_args()

    blind = args.dir / 'language_check_blind.csv'
    labeled = args.dir / 'language_check_blind_labeled.csv'
    if not labeled.exists():
        write_rows(labeled, read_rows(blind))
    rows = read_rows(labeled)
    if [r['check_id'] for r in rows] != [r['check_id'] for r in read_rows(blind)] or \
       [r['text'] for r in rows] != [r['text'] for r in read_rows(blind)]:
        raise SystemExit('Labeled file does not match the blind file (ids or texts differ).')

    color = not args.no_color
    if color and os.name == 'nt':
        os.system('')  # enable ANSI escape codes in the Windows console

    position = 0 if args.review else next((i for i, r in enumerate(rows) if not r['human_label']), len(rows))
    while 0 <= position < len(rows):
        row = rows[position]
        done = sum(1 for r in rows if r['human_label'])
        show(row, position, len(rows), done, color)
        key = input(' > ').strip().lower()
        if key == 'q':
            break
        if key == 'b':
            position = max(position - 1, 0)
            continue
        if key == 's':
            position += 1
            continue
        if key not in LABELS:
            continue
        row['human_label'] = LABELS[key]
        note = input(f" note (Enter = keep '{row['note']}'): ").strip()
        if note:
            row['note'] = note
        write_rows(labeled, rows)
        position += 1

    done = sum(1 for r in rows if r['human_label'])
    missing = [r['check_id'] for r in rows if not r['human_label']]
    print(f'\nSaved to {labeled}  ({done}/{len(rows)} labeled)')
    if missing:
        print('Still unlabeled:', ', '.join(missing))
    else:
        print('All rows labeled.')
        if args.dir.name == 'non_en_check':
            if __package__ in (None, ''):
                sys.path.insert(0, str(ROOT))
            from scripts.defense.review_non_en import finalize, RESULT
            counts = finalize(args.dir)
            print(f"Excluded {counts.get('non_en', 0)} records. Saved to {args.dir / RESULT}")


if __name__ == '__main__':
    sys.exit(main())
