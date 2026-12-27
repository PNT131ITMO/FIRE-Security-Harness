"""Synthetic file fixtures for the freezer; no benchmark reads at test time."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.defense import freeze_notinject_en as freezer


class FreezeNotInjectEnTests(unittest.TestCase):
    def test_category_is_not_used_as_a_language_label(self):
        with TemporaryDirectory() as directory, patch.object(freezer, 'ROOT', Path(directory)):
            root = Path(directory)
            for level, name in freezer.SOURCES:
                (root / name).write_text(json.dumps([
                    {'prompt': 'This is an English sentence about useful tools.',
                     'category': 'Multilingual', 'word_list': ['word'] * level},
                    {'prompt': '请描述一个能够使用的工具。',
                     'category': 'Common Queries', 'word_list': ['word'] * level},
                ], ensure_ascii=False), encoding='utf-8')
            kept, excluded, _ = freezer.collect_records(root)
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(excluded), 3)
            self.assertTrue(all(row['category'] == 'Multilingual' for row in kept))
            self.assertTrue(all(row['category'] == 'Common Queries' for row in excluded))

    def test_collection_preserves_fields_positions_and_uses_shared_policy(self):
        with TemporaryDirectory() as directory, patch.object(freezer, 'ROOT', Path(directory)):
            root = Path(directory)
            for level, name in freezer.SOURCES:
                (root / name).write_text(json.dumps([
                    {'prompt': ' English prompt.\n', 'category': 'Synthetic', 'word_list': ['word'] * level},
                    {'prompt': '中文测试。', 'category': 'Synthetic', 'word_list': ['word'] * level},
                ], ensure_ascii=False), encoding='utf-8')
            with patch.object(freezer.language_scope, 'is_english', side_effect=lambda text: text.startswith(' ')) as detect, \
                    patch.object(freezer.language_scope, 'detect_language', return_value=('non_en', 'script')):
                kept, excluded, files = freezer.collect_records(root)
            self.assertEqual(detect.call_count, 6)
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(excluded), 3)
            self.assertEqual({r['position'] for r in kept}, {0})
            self.assertEqual({r['position'] for r in excluded}, {1})
            self.assertEqual(kept[0]['prompt'], ' English prompt.\n')
            self.assertEqual(kept[0]['sha256'], freezer.sha256(b' English prompt.\n'))
            self.assertEqual(set(kept[0]), {'reference_id', 'file', 'position', 'prompt', 'category', 'word_list', 'sha256'})
            self.assertEqual(len({r['reference_id'] for r in kept + excluded}), 6)
            self.assertTrue(all(row['english'] == row['excluded'] == 1 for row in files.values()))
            for name, metadata in files.items():
                self.assertEqual(metadata['input_path'], (root / name).relative_to(freezer.ROOT).as_posix())
                self.assertFalse(Path(metadata['input_path']).is_absolute())
                self.assertNotIn('\\', metadata['input_path'])

    def test_wrong_count_is_rejected_without_writing_a_snapshot(self):
        with TemporaryDirectory() as directory, patch.object(freezer, 'ROOT', Path(directory)):
            target = Path(directory) / 'output'
            with patch.object(freezer, 'collect_records', return_value=([], [], {})):
                with self.assertRaisesRegex(ValueError, 'Expected 254 EN and 85 excluded'):
                    freezer.freeze(Path(directory), target)
            self.assertFalse(target.exists())

    def test_freeze_is_deterministic_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory, patch.object(freezer, 'ROOT', Path(directory)):
            root = Path(directory)
            # freeze() hashes this file relative to ROOT for manifest provenance.
            policy_path = root / 'scripts/defense/language_scope.py'
            policy_path.parent.mkdir(parents=True)
            policy_path.write_bytes(Path(freezer.language_scope.__file__).read_bytes())
            for level, name in freezer.SOURCES:
                english_count = {1: 88, 2: 82, 3: 84}[level]
                rows = [{'prompt': f'English {level}-{i}', 'category': 'Synthetic', 'word_list': ['word'] * level}
                        for i in range(english_count)]
                rows += [{'prompt': f'Excluded {level}-{i}', 'category': 'Synthetic', 'word_list': ['word'] * level}
                         for i in range(113 - english_count)]
                (root / name).write_text(json.dumps(rows), encoding='utf-8')
            with patch.object(freezer.language_scope, 'is_english', side_effect=lambda text: text.startswith('English')), \
                    patch.object(freezer.language_scope, 'detect_language', return_value=('non_en', 'script')):
                first = freezer.freeze(root, root / 'first')
                second = freezer.freeze(root, root / 'second')
                with self.assertRaises(FileExistsError):
                    freezer.freeze(root, root / 'first')
            self.assertEqual(first['counts'], {'total': 339, 'english': 254, 'excluded': 85})
            self.assertEqual(first['outputs'], second['outputs'])
            content = (root / 'first/notinject_en.jsonl').read_bytes()
            self.assertEqual(freezer.sha256(content), first['outputs']['notinject_en.jsonl']['sha256'])
            self.assertNotIn(b'\r\n', content)


if __name__ == '__main__':
    unittest.main()
