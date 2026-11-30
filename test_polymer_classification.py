"""Check notebook classification without running fingerprinting or model training."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd


class PolymerClassificationTests(unittest.TestCase):
    def test_notebook_classification(self):
        for path in Path(__file__).parent.glob('Report*.ipynb'):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding='utf-8'))
                namespace = {}
                for cell in notebook['cells']:
                    source = ''.join(cell.get('source', []))
                    if 'def classify_component' in source or 'def classify_dataset' in source:
                        source = source.split('chemical_class_flags, chemical_classification_errors =')[0]
                        exec(compile(ast.parse(source), str(path), 'exec'), namespace)
                classify = namespace['classify_polymer']
                dataset = namespace['classify_dataset']

                def winner(*smiles, ratios=None):
                    flags = classify(*smiles, ratios=ratios)
                    self.assertEqual(sum(flags.values()), 1)
                    return next(code for code, flag in flags.items() if flag)

                ester, ether, amide = '*CCOC(=O)*', '*CCO*', '*CCNC(=O)*'
                multi = '*CCOCCOC(=O)*'
                _, raw_flags = namespace['poly'].polyinfo_classifier(multi, return_flag=True)
                self.assertGreater(sum(raw_flags.values()), 1)
                self.assertEqual(winner(multi), 'class_PEST')
                for class_id, code in enumerate(namespace['CLASS_CODES'], 1):
                    with patch.object(namespace['poly'], 'polyinfo_classifier',
                                      return_value=(class_id, {code: True})):
                        namespace['classify_component'].cache_clear()
                        self.assertEqual(winner('*CC*'), 'class_' + code)
                namespace['classify_component'].cache_clear()
                self.assertEqual(winner(ester, ether, ester, amide,
                                        ratios=[30, 40, 20, 10]), 'class_PEST')
                self.assertEqual(winner(ester, ether, ratios=[.2, .8]), 'class_POXI')
                self.assertEqual(winner(ester, ether, ratios=[7, 3]), 'class_PEST')
                self.assertEqual(winner(ester, ether, ratios=[1, 1]), 'class_POXI')
                self.assertEqual(winner(ether, ester, ratios=[1, 1]), 'class_POXI')
                self.assertEqual(winner('invalid', ether, ratios=[0, 1]), 'class_POXI')
                for ratios in (None, [1], [0, 0], [-1, 2], [float('nan'), 1],
                               [float('inf'), 1], [[1, 2]]):
                    with self.assertRaises((ValueError, TypeError)):
                        classify(ester, ether, ratios=ratios)
                for smiles in ('invalid', 'CC', '', '*C(*)*'):
                    with self.assertRaises(ValueError):
                        classify(smiles)
                with self.assertRaises(ValueError):
                    classify()

                # Shuffled columns, a missing middle slot, and duplicate row indices.
                data = pd.DataFrame({
                    'smiles_3': [ether, None, None, ether, ether],
                    'copoly_ratio_1': [20, 1, 1, 1, 1],
                    'smiles_1': [ester, '*CC*', 'invalid', ester, ester],
                    'copoly_ratio_3': [80, None, None, None, -1],
                    'smiles_2': [None] * 5,
                }, index=[9, 9, 4, 3, 2])
                flags, errors = dataset(data)
                self.assertTrue(flags.index.equals(data.index))
                self.assertEqual(flags.iloc[0]['class_POXI'], True)
                self.assertEqual(flags.iloc[1]['class_PHYC'], True)
                self.assertTrue(flags.iloc[2:].isna().all().all())
                self.assertEqual(errors['row_position'].tolist(), [2, 3, 4])
                self.assertEqual(flags.fillna(False).sum().sum(), 2)
                empty, errors = dataset(data.iloc[:0])
                self.assertEqual(empty.shape, (0, 21))
                self.assertTrue(errors.empty)
                failed, errors = dataset(data.iloc[2:])
                self.assertTrue(failed.isna().all().all())
                self.assertEqual(len(errors), 3)
                with self.assertRaises(ValueError):
                    dataset(pd.DataFrame({'other': [1]}))


if __name__ == '__main__':
    unittest.main()
