"""Exercise both notebook training workflows with a small synthetic dataset."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold, train_test_split
from xgboost import XGBRegressor


class PolymerEnsembleTests(unittest.TestCase):
    def test_training_and_held_out_predictions(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(242, 5)).astype(np.float32)
        X[:, 0] = np.arange(len(X))
        data = pd.DataFrame({
            'weighted_count_fp': list(X),
            'tg': 300 + X[:, 0] / 2 + 10 * X[:, 1],
        }, index=[7] * len(X))
        flags = pd.DataFrame(False, index=data.index,
                             columns=['class_PHYC', 'class_POXI', 'class_PSIL'])
        flags.iloc[:80, 0] = True
        flags.iloc[80:160, 1] = True
        flags.iloc[240:, 2] = True

        def small_search(**kwargs):
            kwargs.update(n_iter=1, cv=KFold(2, shuffle=True, random_state=42),
                          param_distributions={'n_estimators': [5], 'max_depth': [2]})
            return RandomizedSearchCV(**kwargs)

        for path in Path(__file__).parent.glob('Report*.ipynb'):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding='utf-8'))
                sources = [''.join(c.get('source', [])) for c in notebook['cells']]
                start = next(i for i, s in enumerate(sources)
                             if 'best_model_type_by_class = {' in s)
                env = {'np': np, 'pd': pd, 'df_tg': data.copy(),
                       'clone': clone, 'RandomForestRegressor': RandomForestRegressor,
                       'XGBRegressor': XGBRegressor, 'RandomizedSearchCV': small_search,
                       'RepeatedKFold': RepeatedKFold, 'train_test_split': train_test_split,
                       'mean_absolute_error': mean_absolute_error,
                       'mean_squared_error': mean_squared_error, 'r2_score': r2_score,
                       'chemical_class_flags': flags.copy(),
                       'polymers_by_chemical_class': {
                           name: data.iloc[np.flatnonzero(flags['class_' + name])]
                           for name in ('PHYC', 'POXI', 'PSIL')
                       }, 'display': lambda *args: None}
                fit_rows = []
                original_rf_fit = RandomForestRegressor.fit
                original_xgb_fit = XGBRegressor.fit

                def record_rf(model, features, target, **kwargs):
                    fit_rows.append(('base', set(features[:, 0].astype(int))))
                    return original_rf_fit(model, features, target, **kwargs)

                def record_xgb(model, features, target, **kwargs):
                    if features.shape[1] == 5:
                        fit_rows.append(('base', set(features[:, 0].astype(int))))
                    return original_xgb_fit(model, features, target, **kwargs)

                with contextlib.redirect_stdout(io.StringIO()), \
                        patch('sklearn.model_selection.RandomizedSearchCV', small_search), \
                        patch.object(RandomForestRegressor, 'fit', record_rf), \
                        patch.object(XGBRegressor, 'fit', record_xgb):
                    for i in (start, start + 2):
                        exec(compile(sources[i], str(path), 'exec'), env)
                    original_predictions = env['ensemble_test_predictions'].copy()
                    fitted_specialists = env['best_models_by_class'].copy()
                    original_fit_count = len(fit_rows)
                    with patch('sklearn.model_selection.RandomizedSearchCV',
                               side_effect=AssertionError('No retuning allowed')):
                        exec(compile(sources[start + 4], str(path), 'exec'), env)
                    self.assertEqual(len(fit_rows), original_fit_count)
                    self.assertEqual(env['best_models_by_class'], fitted_specialists)
                    np.testing.assert_array_equal(env['ensemble_test_predictions'],
                                                  original_predictions)
                    np.testing.assert_array_equal(env['ensemble_class_one_hot'].sum(axis=1),
                                                  np.ones(len(data)))
                    self.assertEqual(env['X_stack_with_class'].shape[1], 7)
                    np.testing.assert_array_equal(env['X_stack_with_class'][:, :3], env['X_stack'])
                    np.testing.assert_array_equal(
                        env['X_stack_test_with_class'][:, 3:],
                        env['ensemble_class_one_hot'][env['ensemble_test_positions']])
                    self.assertIsNot(env['ensemble_with_class_model'], env['ensemble_model'])
                    self.assertEqual(env['ensemble_with_class_model'].get_params(),
                                     env['ensemble_model'].get_params())
                    self.assertTrue(np.isfinite(env['ensemble_with_class_predictions']).all())

                base = set(env['ensemble_base_positions'])
                stack = set(env['ensemble_stack_positions'])
                test = set(env['ensemble_test_positions'])
                self.assertFalse(base & stack or base & test or stack & test)
                self.assertEqual(base | stack | test, set(range(len(data))))
                self.assertTrue(fit_rows)
                for _, rows in fit_rows:
                    self.assertTrue(rows <= base)
                self.assertEqual(set(env['best_models_by_class']),
                                 {'PHYC', 'POXI', 'Unclassified'})
                self.assertEqual(env['X_stack'].shape, (len(stack), 3))
                self.assertTrue(np.isfinite(env['ensemble_test_predictions']).all())
                np.testing.assert_allclose(
                    env['predict_tg_ensemble'](X[env['ensemble_test_positions']]),
                    env['ensemble_test_predictions'])
                for name, model in env['best_models_by_class'].items():
                    self.assertIs(model, env['tuned_models_by_class'][name])
                    self.assertEqual(model.get_params()['n_estimators'], 5)
                    positions = env['ensemble_base_positions']
                    expected = (env['ensemble_class_labels'][positions] == name).sum()
                    result = env['individual_model_results'].set_index('Class').loc[name]
                    self.assertEqual(result['Train samples'], expected)
                self.assertTrue(np.isfinite(env['ensemble_results']['RMSE (K)']).all())


if __name__ == '__main__':
    unittest.main()
