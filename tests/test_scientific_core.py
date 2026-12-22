import random
import unittest

import numpy as np
from numpy import testing as npt

from oncoverse.core import (
    MinMaxScaler,
    MissingValueImputer,
    StandardScaler,
    as_float_array,
    correlation_matrix,
    cosine_similarity,
    covariance_matrix,
    l2_normalize,
    matrix_multiply,
    summary_statistics,
    train_test_split,
)
from oncoverse.random_seeds import set_random_seed, validate_random_seed


class ArrayValidationTests(unittest.TestCase):
    def test_converts_numeric_input_without_mutating_it(self):
        source = [[1, 2], [3, 4]]
        result = as_float_array(source, name="X", ndim=2)

        self.assertEqual(result.dtype, np.float64)
        npt.assert_array_equal(result, source)
        result[0, 0] = 99
        self.assertEqual(source[0][0], 1)

    def test_rejects_scalar_empty_and_wrong_dimensional_input(self):
        invalid = [(1, 2), ([], (1, 2)), ([[1, 2]], 1)]
        for values, ndim in invalid:
            with self.subTest(values=values, ndim=ndim):
                with self.assertRaises(ValueError):
                    as_float_array(values, ndim=ndim)

    def test_rejects_ragged_non_numeric_and_complex_input(self):
        for values in ([[1], [2, 3]], [["invalid"]], [1 + 2j]):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "numeric"):
                    as_float_array(values)

    def test_rejects_missing_and_infinite_values(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    as_float_array([1, value])

    def test_can_allow_missing_values_but_not_infinity(self):
        result = as_float_array([1, np.nan], allow_nan=True)
        self.assertTrue(np.isnan(result[1]))
        with self.assertRaisesRegex(ValueError, "infinite"):
            as_float_array([1, np.inf], allow_nan=True)


class MinMaxScalerTests(unittest.TestCase):
    def test_scaling_and_inverse_transform_preserve_constant_features(self):
        values = np.array([[0.0, 5.0], [10.0, 5.0]])
        scaler = MinMaxScaler(feature_range=(-1.0, 1.0))

        transformed = scaler.fit_transform(values)

        npt.assert_allclose(transformed, [[-1.0, -1.0], [1.0, -1.0]])
        npt.assert_allclose(scaler.inverse_transform(transformed), values)
        self.assertEqual(scaler.n_features_in_, 2)

    def test_new_data_uses_training_statistics(self):
        scaler = MinMaxScaler().fit([[0.0, 2.0], [2.0, 4.0]])

        transformed = scaler.transform([[1.0, 3.0], [3.0, 5.0]])

        npt.assert_allclose(transformed, [[0.5, 0.5], [1.5, 1.5]])

    def test_rejects_invalid_feature_ranges(self):
        for feature_range in ([1, 1], [2, 1], [0, np.inf], [0], [0, 1j]):
            with self.subTest(feature_range=feature_range):
                with self.assertRaises(ValueError):
                    MinMaxScaler(feature_range)

    def test_requires_fit_and_matching_features(self):
        scaler = MinMaxScaler()
        with self.assertRaises(RuntimeError):
            scaler.transform([[1.0]])
        scaler.fit([[1.0], [2.0]])
        with self.assertRaisesRegex(ValueError, "features"):
            scaler.transform([[1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "features"):
            scaler.inverse_transform([[1.0, 2.0]])

    def test_rejects_missing_and_infinite_input(self):
        scaler = MinMaxScaler()
        for values in ([[np.nan]], [[np.inf]]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    scaler.fit(values)


class StandardScalerTests(unittest.TestCase):
    def test_standardization_and_inverse_transform(self):
        values = np.array([[1.0, 2.0], [3.0, 6.0]])
        scaler = StandardScaler()

        transformed = scaler.fit_transform(values)

        npt.assert_allclose(scaler.mean_, [2.0, 4.0])
        npt.assert_allclose(scaler.scale_, [1.0, 2.0])
        npt.assert_allclose(transformed, [[-1.0, -1.0], [1.0, 1.0]])
        npt.assert_allclose(scaler.inverse_transform(transformed), values)

    def test_constant_features_transform_to_zero(self):
        transformed = StandardScaler().fit_transform([[5.0, 1.0], [5.0, 3.0]])
        npt.assert_allclose(transformed, [[0.0, -1.0], [0.0, 1.0]])

    def test_sample_standard_deviation(self):
        scaler = StandardScaler(ddof=1).fit([[1.0], [3.0]])
        npt.assert_allclose(scaler.scale_, [np.sqrt(2.0)])
        npt.assert_allclose(scaler.transform([[1.0], [3.0]]), [[-1 / np.sqrt(2)], [1 / np.sqrt(2)]])

    def test_validates_ddof_fitting_and_features(self):
        for ddof in (-1, 1.5, True):
            with self.subTest(ddof=ddof):
                with self.assertRaises(ValueError):
                    StandardScaler(ddof=ddof)
        with self.assertRaises(ValueError):
            StandardScaler(ddof=1).fit([[1.0]])

        scaler = StandardScaler()
        with self.assertRaises(RuntimeError):
            scaler.transform([[1.0]])
        scaler.fit([[1.0], [2.0]])
        with self.assertRaisesRegex(ValueError, "features"):
            scaler.transform([[1.0, 2.0]])


class MissingValueImputerTests(unittest.TestCase):
    def test_mean_imputation_uses_fitted_feature_statistics(self):
        training = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
        original = training.copy()
        imputer = MissingValueImputer(strategy="mean")

        transformed = imputer.fit_transform(training)
        new_values = imputer.transform([[np.nan, 6.0], [5.0, np.nan]])

        npt.assert_allclose(imputer.statistics_, [2.0, 6.0])
        npt.assert_allclose(transformed, [[1.0, 6.0], [3.0, 4.0], [2.0, 8.0]])
        npt.assert_allclose(new_values, [[2.0, 6.0], [5.0, 6.0]])
        npt.assert_array_equal(training, original)

    def test_median_and_constant_strategies(self):
        values = [[1.0], [np.nan], [9.0], [3.0]]
        median = MissingValueImputer(strategy="median").fit(values)
        constant = MissingValueImputer(strategy="constant", fill_value=-1).fit(values)

        npt.assert_allclose(median.statistics_, [3.0])
        npt.assert_allclose(constant.transform(values), [[1.0], [-1.0], [9.0], [3.0]])

    def test_all_missing_columns_require_explicit_handling(self):
        values = [[np.nan, 1.0], [np.nan, 3.0]]
        for strategy in ("mean", "median"):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "all-missing"):
                    MissingValueImputer(strategy).fit(values)
        imputer = MissingValueImputer("constant", fill_value=0).fit(values)
        npt.assert_array_equal(imputer.transform(values), [[0.0, 1.0], [0.0, 3.0]])

    def test_validates_configuration_and_input(self):
        with self.assertRaises(ValueError):
            MissingValueImputer("unknown")
        for fill_value in (np.nan, np.inf, "invalid"):
            with self.subTest(fill_value=fill_value):
                with self.assertRaises(ValueError):
                    MissingValueImputer("constant", fill_value)
        with self.assertRaises(RuntimeError):
            MissingValueImputer().transform([[np.nan]])
        with self.assertRaisesRegex(ValueError, "infinite"):
            MissingValueImputer().fit([[np.inf]])

        imputer = MissingValueImputer().fit([[1.0], [np.nan]])
        with self.assertRaisesRegex(ValueError, "features"):
            imputer.transform([[np.nan, 1.0]])


class StatisticsTests(unittest.TestCase):
    def test_column_summary_statistics(self):
        values = [[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]]

        result = summary_statistics(values)

        self.assertEqual(result["count"], 3)
        expected = {
            "mean": [3.0, 6.0],
            "variance": [8 / 3, 32 / 3],
            "std": [np.sqrt(8 / 3), np.sqrt(32 / 3)],
            "min": [1.0, 2.0],
            "q25": [2.0, 4.0],
            "median": [3.0, 6.0],
            "q75": [4.0, 8.0],
            "max": [5.0, 10.0],
        }
        for key, expected_values in expected.items():
            with self.subTest(statistic=key):
                npt.assert_allclose(result[key], expected_values)

    def test_whole_array_summary_and_ddof(self):
        result = summary_statistics([1.0, 2.0, 3.0, 4.0], axis=None)
        self.assertEqual(result["count"], 4)
        npt.assert_allclose(result["mean"], 2.5)
        npt.assert_allclose(result["variance"], 1.25)
        npt.assert_allclose(result["q25"], 1.75)
        npt.assert_allclose(result["median"], 2.5)
        npt.assert_allclose(result["q75"], 3.25)

        sample = summary_statistics([1.0, 3.0], ddof=1)
        npt.assert_allclose(sample["variance"], 2.0)
        npt.assert_allclose(sample["std"], np.sqrt(2.0))

    def test_rejects_invalid_axis_and_ddof(self):
        for axis in (2, -3, 1.5, True):
            with self.subTest(axis=axis):
                with self.assertRaises(ValueError):
                    summary_statistics([1.0, 2.0], axis=axis)
        for ddof in (-1, 2, 1.5):
            with self.subTest(ddof=ddof):
                with self.assertRaises(ValueError):
                    summary_statistics([1.0, 2.0], ddof=ddof)

    def test_rejects_missing_and_infinite_values(self):
        for values in ([1.0, np.nan], [1.0, np.inf]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    summary_statistics(values)


class MatrixTests(unittest.TestCase):
    def test_matrix_matrix_vector_and_inner_products(self):
        matrix = [[1.0, 2.0], [3.0, 4.0]]
        npt.assert_allclose(matrix_multiply(matrix, [[5.0], [6.0]]), [[17.0], [39.0]])
        npt.assert_allclose(matrix_multiply(matrix, [5.0, 6.0]), [17.0, 39.0])
        self.assertAlmostEqual(matrix_multiply([1.0, 2.0], [3.0, 4.0]), 11.0)

    def test_matrix_multiplication_validates_shapes_and_values(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            matrix_multiply([[1.0, 2.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            matrix_multiply([[np.nan]], [[1.0]])

    def test_l2_normalization_handles_rows_columns_and_zero_vectors(self):
        values = [[3.0, 4.0], [0.0, 0.0], [-3.0, 4.0]]
        npt.assert_allclose(
            l2_normalize(values),
            [[0.6, 0.8], [0.0, 0.0], [-0.6, 0.8]],
        )
        npt.assert_allclose(l2_normalize([[3.0, 0.0], [4.0, 0.0]], axis=0), [[0.6, 0.0], [0.8, 0.0]])
        npt.assert_allclose(l2_normalize([3.0, 4.0], axis=None), [0.6, 0.8])

    def test_l2_normalization_is_stable_for_extreme_magnitudes(self):
        npt.assert_allclose(l2_normalize([1e308, 1e308]), [1 / np.sqrt(2), 1 / np.sqrt(2)])
        npt.assert_allclose(l2_normalize([1e-300, 0.0]), [1.0, 0.0])

    def test_l2_normalization_validates_axis_and_dimensions(self):
        with self.assertRaises(ValueError):
            l2_normalize([1.0, 2.0], axis=2)
        with self.assertRaises(ValueError):
            l2_normalize(np.ones((2, 2, 2)))

    def test_cosine_similarity(self):
        left = [[1.0, 0.0], [0.0, 0.0]]
        right = [[1.0, 0.0], [0.0, 1.0]]
        npt.assert_allclose(cosine_similarity(left, right), [[1.0, 0.0], [0.0, 0.0]])
        npt.assert_allclose(cosine_similarity([[1.0, 1.0]]), [[1.0]])
        with self.assertRaisesRegex(ValueError, "features"):
            cosine_similarity([[1.0]], [[1.0, 2.0]])

    def test_covariance_matrix(self):
        values = [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]
        npt.assert_allclose(covariance_matrix(values), [[2 / 3, 4 / 3], [4 / 3, 8 / 3]])
        npt.assert_allclose(covariance_matrix(values, ddof=1), [[1.0, 2.0], [2.0, 4.0]])
        with self.assertRaises(ValueError):
            covariance_matrix(values, ddof=3)

    def test_correlation_matrix_handles_constant_features(self):
        values = [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]
        npt.assert_allclose(correlation_matrix(values), np.ones((2, 2)))
        npt.assert_allclose(
            correlation_matrix([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]),
            [[1.0, 0.0], [0.0, 0.0]],
        )
        with self.assertRaisesRegex(ValueError, "two observations"):
            correlation_matrix([[1.0, 2.0]])


class TrainTestSplitTests(unittest.TestCase):
    def test_reproducible_split_preserves_row_target_alignment(self):
        X = np.arange(20, dtype=float).reshape(10, 2)
        y = np.arange(10)

        first = train_test_split(X, y, test_size=0.3, seed=7)
        second = train_test_split(X, y, test_size=0.3, seed=7)

        for first_part, second_part in zip(first, second):
            npt.assert_array_equal(first_part, second_part)
        X_train, X_test, y_train, y_test = first
        self.assertEqual((len(X_train), len(X_test)), (7, 3))
        npt.assert_array_equal(X_train[:, 0] / 2, y_train)
        npt.assert_array_equal(X_test[:, 0] / 2, y_test)
        self.assertEqual(set(y_train).intersection(y_test), set())

        different = train_test_split(X, y, test_size=0.3, seed=8)
        self.assertFalse(np.array_equal(first[1], different[1]))

    def test_split_without_targets(self):
        X_train, X_test = train_test_split(np.arange(10).reshape(5, 2), seed=1)
        self.assertEqual((X_train.shape, X_test.shape), ((4, 2), (1, 2)))

    def test_split_does_not_change_global_random_state(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(99)
        expected = np.random.random(3)
        np.random.seed(99)

        train_test_split(np.arange(20).reshape(10, 2), seed=123)
        actual = np.random.random(3)

        npt.assert_array_equal(actual, expected)

    def test_validates_data_size_fraction_and_seed(self):
        for test_size in (0, 1, -0.1, np.nan, True, "0.2"):
            with self.subTest(test_size=test_size):
                with self.assertRaises(ValueError):
                    train_test_split(np.ones((3, 2)), test_size=test_size)
        with self.assertRaisesRegex(ValueError, "training sample"):
            train_test_split(np.ones((2, 2)), test_size=0.9)
        with self.assertRaisesRegex(ValueError, "two samples"):
            train_test_split(np.ones((1, 2)))
        for seed in (-1, 2**32, 1.5, True):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    train_test_split(np.ones((3, 2)), seed=seed)

    def test_validates_target_alignment_and_array_dimensions(self):
        X = np.ones((3, 2))
        with self.assertRaisesRegex(ValueError, "same number"):
            train_test_split(X, [1, 2])
        with self.assertRaises(ValueError):
            train_test_split(X, 1)
        with self.assertRaises(ValueError):
            train_test_split([1, 2, 3])
        with self.assertRaises(ValueError):
            train_test_split([[1, 2], [3, np.nan], [4, 5]])


class RandomSeedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())

    def test_seed_reproduces_python_and_numpy_sequences(self):
        set_random_seed(123)
        python_first = [random.random() for _ in range(3)]
        numpy_first = np.random.random(3)

        set_random_seed(123)
        python_second = [random.random() for _ in range(3)]
        numpy_second = np.random.random(3)

        self.assertEqual(python_first, python_second)
        npt.assert_array_equal(numpy_first, numpy_second)

    def test_seed_validation(self):
        self.assertEqual(validate_random_seed(np.int64(5)), 5)
        for seed in (-1, 2**32, 1.5, True, "5"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    validate_random_seed(seed)


if __name__ == "__main__":
    unittest.main()
