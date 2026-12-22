from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import inspect
from typing import Any, Callable

from .lazy import OptionalDependencyError, require
from .registry import LibraryStatus, inspect_library


@dataclass(frozen=True)
class APIEntry:
    package: str
    path: str
    purpose: str
    inputs: str
    returns: str
    example: str


@dataclass(frozen=True)
class APIVerification:
    entry: APIEntry
    status: LibraryStatus
    resolved: bool
    signature: str | None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self.entry)
        value.update(
            version=self.status.version,
            available=self.status.available,
            compatible=self.status.compatible,
            resolved=self.resolved,
            installed_signature=self.signature,
            error=self.error,
        )
        return value


def _group(package: str, rows) -> tuple[APIEntry, ...]:
    return tuple(APIEntry(package, *row) for row in rows)


API_CATALOGUE = tuple(
    entry
    for group in (
        _group("numpy", (
            ("array", "Create a numeric array", "object; dtype=None; copy=True", "ndarray", "np.array([[1, 2]], dtype=float)"),
            ("asarray", "Convert array-like input", "a; dtype=None; order=None", "ndarray", "np.asarray([1, 2])"),
            ("stack", "Join arrays along a new axis", "arrays; axis=0", "ndarray", "np.stack([a, b], axis=0)"),
            ("concatenate", "Join arrays along an existing axis", "arrays; axis=0", "ndarray", "np.concatenate([a, b], axis=0)"),
            ("unique", "Find or count unique values", "ar; return_counts=False; axis=None", "ndarray or tuple", "np.unique(x, return_counts=True)"),
            ("where", "Select values by condition", "condition; x=None; y=None", "ndarray or tuple", "np.where(x > 0, x, 0)"),
            ("random.default_rng", "Create a generator-based random source", "seed=None", "Generator", "rng = np.random.default_rng(42)"),
            ("linalg.svd", "Singular-value decomposition", "a; full_matrices=True; compute_uv=True", "tuple or ndarray", "u, s, vt = np.linalg.svd(X)"),
            ("linalg.eigh", "Hermitian eigenvalue decomposition", "a; UPLO='L'", "tuple of ndarrays", "values, vectors = np.linalg.eigh(X)"),
            ("linalg.norm", "Matrix or vector norm", "x; ord=None; axis=None", "scalar or ndarray", "np.linalg.norm(x, axis=1)"),
        )),
        _group("pandas", (
            ("read_csv", "Read a delimited file", "filepath_or_buffer; sep=','; **kwargs", "DataFrame", "pd.read_csv('table.csv')"),
            ("read_parquet", "Read a Parquet file", "path; columns=None; **kwargs", "DataFrame", "pd.read_parquet('table.parquet')"),
            ("DataFrame", "Construct labeled two-dimensional data", "data=None; index=None; columns=None", "DataFrame", "pd.DataFrame({'x': [1, 2]})"),
            ("concat", "Concatenate tables", "objs; axis=0; **kwargs", "DataFrame/Series", "pd.concat([a, b], ignore_index=True)"),
            ("merge", "Join tables on keys", "left; right; how='inner'; on=None", "DataFrame", "pd.merge(a, b, on='sample_id')"),
            ("core.groupby.DataFrameGroupBy.aggregate", "Aggregate grouped table rows", "func=None; *args; **kwargs", "DataFrame/Series", "df.groupby('group')['x'].mean()"),
            ("pivot_table", "Reshape and aggregate a table", "data; values=None; index=None; columns=None; aggfunc='mean'", "DataFrame", "pd.pivot_table(df, values='x', index='a', columns='b')"),
            ("isna", "Detect missing values", "obj", "DataFrame/Series/ndarray", "pd.isna(df)"),
            ("fillna", "Fill missing values", "value; method=None; **kwargs", "DataFrame/Series", "df.fillna(df.median(numeric_only=True))"),
            ("dropna", "Drop rows or columns with missing values", "axis=0; how='any'; thresh=None", "DataFrame/Series", "df.dropna(subset=['x'])"),
        )),
        _group("polars", (
            ("read_csv", "Read CSV into a DataFrame", "source; **kwargs", "DataFrame", "pl.read_csv('table.csv')"),
            ("scan_parquet", "Create a lazy Parquet scan", "source; **kwargs", "LazyFrame", "pl.scan_parquet('table.parquet').collect()"),
            ("DataFrame", "Construct a DataFrame", "data=None; schema=None; **kwargs", "DataFrame", "pl.DataFrame({'x': [1, 2]})"),
        )),
        _group("scipy", (
            ("stats.ttest_ind", "Independent two-sample t-test", "a; b; axis=0; equal_var=True; **kwargs", "TtestResult", "stats.ttest_ind(a, b, equal_var=False)"),
            ("stats.mannwhitneyu", "Rank-sum test", "x; y; alternative='two-sided'; **kwargs", "MannwhitneyuResult", "stats.mannwhitneyu(a, b)"),
            ("linalg.solve", "Solve a linear system", "a; b; lower=False; **kwargs", "ndarray", "linalg.solve(A, b)"),
            ("linalg.eigh", "Symmetric/Hermitian eigendecomposition", "a; b=None; lower=True; **kwargs", "ndarray or tuple", "linalg.eigh(A)"),
            ("optimize.minimize", "Numerically minimize an objective", "fun; x0; args=(); method=None; **kwargs", "OptimizeResult", "optimize.minimize(fun, x0, method='BFGS')"),
            ("sparse.csr_matrix", "Create compressed sparse rows", "arg1; shape=None; dtype=None", "csr_matrix", "sparse.csr_matrix(X)"),
            ("spatial.distance.cdist", "Pairwise distances", "XA; XB; metric='euclidean'; **kwargs", "ndarray", "spatial.distance.cdist(X, Y)"),
            ("signal.butter", "Design a Butterworth filter", "N; Wn; btype='low'; analog=False; output='ba'", "ndarray or tuple", "b, a = signal.butter(4, 0.1)"),
            ("signal.sosfiltfilt", "Zero-phase SOS filtering", "sos; x; axis=-1; **kwargs", "ndarray", "signal.sosfiltfilt(sos, x)"),
        )),
        _group("matplotlib", (
            ("pyplot.subplots", "Create a figure and axes", "nrows=1; ncols=1; **kwargs", "tuple(Figure, Axes)", "fig, ax = plt.subplots()"),
            ("axes.Axes.plot", "Plot line data", "x; y; **kwargs", "list of Line2D", "ax.plot(x, y, label='risk')"),
            ("axes.Axes.hist", "Plot a histogram", "x; bins=None; **kwargs", "tuple", "ax.hist(values, bins=20)"),
            ("axes.Axes.set_xlabel", "Set the horizontal axis label", "xlabel; **kwargs", "Text", "ax.set_xlabel('Risk score')"),
        )),
        _group("plotly", (
            ("graph_objects.Figure", "Construct an interactive figure", "data=None; layout=None; **kwargs", "Figure", "go.Figure(go.Scatter(x=x, y=y))"),
            ("graph_objects.Figure.write_html", "Write an interactive HTML figure", "file; **kwargs", "None", "fig.write_html('figure.html')"),
        )),
        _group("scikit-learn", (
            ("pipeline.Pipeline", "Compose preprocessing and estimation", "steps; memory=None; verbose=False", "Pipeline", "Pipeline([('scale', StandardScaler()), ('model', LogisticRegression())])"),
            ("compose.ColumnTransformer", "Apply column-specific transformers", "transformers; remainder='drop'; **kwargs", "ColumnTransformer", "ColumnTransformer([('num', StandardScaler(), numeric_columns)])"),
            ("impute.SimpleImputer", "Fill missing feature values", "strategy='mean'; missing_values=nan; **kwargs", "SimpleImputer", "SimpleImputer(strategy='median')"),
            ("preprocessing.StandardScaler", "Standardize features", "with_mean=True; with_std=True; **kwargs", "StandardScaler", "StandardScaler().fit(X)"),
            ("decomposition.PCA", "Linear dimensionality reduction", "n_components=None; **kwargs", "PCA", "PCA(n_components=2).fit_transform(X)"),
            ("linear_model.LogisticRegression", "Binary or multinomial logistic classifier", "C=1.0; solver='lbfgs'; max_iter=100; **kwargs", "LogisticRegression", "LogisticRegression(max_iter=200).fit(X, y)"),
            ("svm.SVC", "Support-vector classifier", "C=1.0; kernel='rbf'; probability=False; **kwargs", "SVC", "SVC(kernel='rbf').fit(X, y)"),
            ("ensemble.RandomForestClassifier", "Ensemble classifier", "n_estimators=100; max_depth=None; random_state=None; **kwargs", "RandomForestClassifier", "RandomForestClassifier(n_estimators=100).fit(X, y)"),
            ("ensemble.RandomForestRegressor", "Ensemble regressor", "n_estimators=100; max_depth=None; random_state=None; **kwargs", "RandomForestRegressor", "RandomForestRegressor(n_estimators=100).fit(X, y)"),
            ("cluster.KMeans", "K-means clustering", "n_clusters=8; n_init='auto'; random_state=None; **kwargs", "KMeans", "KMeans(n_clusters=3, n_init=10).fit(X)"),
            ("cluster.DBSCAN", "Density-based clustering", "eps=0.5; min_samples=5; **kwargs", "DBSCAN", "DBSCAN(eps=0.5, min_samples=5).fit_predict(X)"),
            ("ensemble.IsolationForest", "Unsupervised anomaly detection", "n_estimators=100; contamination='auto'; **kwargs", "IsolationForest", "IsolationForest(random_state=42).fit(X)"),
            ("pipeline.Pipeline.fit", "Fit pipeline stages", "X; y=None; **params", "Pipeline", "pipeline.fit(X, y)"),
            ("pipeline.Pipeline.predict", "Predict with a fitted pipeline", "X; **params", "ndarray", "pipeline.predict(X_test)"),
            ("model_selection.cross_validate", "Evaluate an estimator across folds", "estimator; X; y=None; cv=5; scoring=None; **kwargs", "dict", "cross_validate(model, X, y, cv=5, scoring='roc_auc')"),
            ("model_selection.GroupKFold", "Group-disjoint cross-validation", "n_splits=5", "GroupKFold", "GroupKFold(n_splits=5).split(X, y, groups)"),
            ("model_selection.GridSearchCV", "Exhaustive hyperparameter search", "estimator; param_grid; cv=5; scoring=None; **kwargs", "GridSearchCV", "GridSearchCV(model, {'C': [0.1, 1]}, cv=3).fit(X, y)"),
            ("model_selection.RandomizedSearchCV", "Randomized hyperparameter search", "estimator; param_distributions; n_iter=10; cv=5; **kwargs", "RandomizedSearchCV", "RandomizedSearchCV(model, distributions, n_iter=10).fit(X, y)"),
            ("metrics.accuracy_score", "Classification accuracy", "y_true; y_pred; **kwargs", "float", "accuracy_score(y_true, y_pred)"),
            ("metrics.precision_score", "Classification precision", "y_true; y_pred; average='binary'; **kwargs", "float/ndarray", "precision_score(y_true, y_pred, zero_division=0)"),
            ("metrics.recall_score", "Classification recall", "y_true; y_pred; average='binary'; **kwargs", "float/ndarray", "recall_score(y_true, y_pred, zero_division=0)"),
            ("metrics.f1_score", "Classification F1 score", "y_true; y_pred; average='binary'; **kwargs", "float/ndarray", "f1_score(y_true, y_pred, zero_division=0)"),
            ("metrics.roc_auc_score", "Area under the ROC curve", "y_true; y_score; **kwargs", "float", "roc_auc_score(y_true, probabilities)"),
            ("metrics.log_loss", "Cross-entropy loss", "y_true; y_pred; **kwargs", "float", "log_loss(y_true, probabilities)"),
            ("metrics.confusion_matrix", "Confusion matrix", "y_true; y_pred; labels=None; **kwargs", "ndarray", "confusion_matrix(y_true, y_pred)"),
            ("metrics.classification_report", "Text classification metrics", "y_true; y_pred; **kwargs", "str/dict", "classification_report(y_true, y_pred, output_dict=True)"),
            ("metrics.mean_squared_error", "Mean squared regression error", "y_true; y_pred; **kwargs", "float", "mean_squared_error(y_true, y_pred)"),
            ("metrics.mean_absolute_error", "Mean absolute regression error", "y_true; y_pred; **kwargs", "float", "mean_absolute_error(y_true, y_pred)"),
            ("metrics.r2_score", "Coefficient of determination", "y_true; y_pred; **kwargs", "float", "r2_score(y_true, y_pred)"),
            ("metrics.silhouette_score", "Cluster separation score", "X; labels; metric='euclidean'; **kwargs", "float", "silhouette_score(X, labels)"),
            ("metrics.adjusted_rand_score", "Adjusted Rand clustering agreement", "labels_true; labels_pred", "float", "adjusted_rand_score(labels_true, labels_pred)"),
            ("feature_selection.VarianceThreshold", "Remove low-variance features", "threshold=0.0", "VarianceThreshold", "VarianceThreshold(threshold=0.0).fit_transform(X)"),
            ("feature_selection.SelectKBest", "Select features by a univariate score", "score_func; k=10", "SelectKBest", "SelectKBest(f_classif, k=5).fit_transform(X, y)"),
        )),
        _group("statsmodels", (
            ("api.OLS", "Ordinary least squares", "endog; exog; missing='none'; **kwargs", "OLS", "sm.OLS(y, X).fit()"),
            ("api.Logit", "Logistic regression inference", "endog; exog; **kwargs", "Logit", "sm.Logit(y, X).fit()"),
            ("regression.linear_model.RegressionResults.summary", "Summarize fitted coefficients", "self", "Summary", "result.summary()"),
        )),
        _group("imbalanced-learn", (
            ("over_sampling.SMOTE", "Synthetic minority oversampling", "sampling_strategy='auto'; k_neighbors=5; random_state=None; **kwargs", "SMOTE", "SMOTE(random_state=42).fit_resample(X, y)"),
            ("under_sampling.RandomUnderSampler", "Random majority undersampling", "sampling_strategy='auto'; random_state=None; **kwargs", "RandomUnderSampler", "RandomUnderSampler(random_state=42).fit_resample(X, y)"),
            ("pipeline.Pipeline", "Imbalanced-learn sampling pipeline", "steps; memory=None; verbose=False", "Pipeline", "Pipeline([('smote', SMOTE()), ('model', clf)])"),
        )),
        _group("xgboost", (
            ("XGBClassifier", "Gradient-boosted classifier", "n_estimators=100; max_depth=None; **kwargs", "XGBClassifier", "XGBClassifier(n_estimators=50).fit(X, y)"),
            ("XGBRegressor", "Gradient-boosted regressor", "n_estimators=100; max_depth=None; **kwargs", "XGBRegressor", "XGBRegressor(n_estimators=50).fit(X, y)"),
            ("XGBModel.fit", "Fit an XGBoost model", "X; y; **kwargs", "XGBModel", "model.fit(X_train, y_train)"),
            ("XGBModel.predict", "Predict labels or values", "X; **kwargs", "ndarray", "model.predict(X_test)"),
            ("XGBModel.feature_importances_", "Learned feature gains", "attribute", "ndarray", "model.feature_importances_"),
        )),
        _group("lightgbm", (
            ("LGBMClassifier", "LightGBM classifier", "n_estimators=100; learning_rate=0.1; **kwargs", "LGBMClassifier", "LGBMClassifier(n_estimators=50).fit(X, y)"),
            ("LGBMRegressor", "LightGBM regressor", "n_estimators=100; learning_rate=0.1; **kwargs", "LGBMRegressor", "LGBMRegressor(n_estimators=50).fit(X, y)"),
            ("LGBMModel.fit", "Fit a LightGBM model", "X; y; **kwargs", "LGBMModel", "model.fit(X_train, y_train)"),
            ("LGBMModel.predict", "Predict labels or values", "X; **kwargs", "ndarray", "model.predict(X_test)"),
            ("LGBMModel.feature_importances_", "Split/gain feature importance", "attribute", "ndarray", "model.feature_importances_"),
        )),
        _group("catboost", (
            ("CatBoostClassifier", "CatBoost classifier", "iterations=1000; learning_rate=0.03; **kwargs", "CatBoostClassifier", "CatBoostClassifier(iterations=50, verbose=False).fit(X, y)"),
            ("CatBoostRegressor", "CatBoost regressor", "iterations=1000; learning_rate=0.03; **kwargs", "CatBoostRegressor", "CatBoostRegressor(iterations=50, verbose=False).fit(X, y)"),
            ("CatBoost.fit", "Fit a CatBoost model", "X; y=None; **kwargs", "CatBoost", "model.fit(X_train, y_train, verbose=False)"),
            ("CatBoost.predict", "Predict labels or values", "data; prediction_type='Class'; **kwargs", "ndarray", "model.predict(X_test)"),
            ("CatBoost.get_feature_importance", "Return feature importance", "data=None; **kwargs", "ndarray", "model.get_feature_importance()"),
        )),
        _group("lifelines", (
            ("KaplanMeierFitter", "Kaplan-Meier survival estimator", "alpha=0.05", "KaplanMeierFitter", "KaplanMeierFitter().fit(time, event)"),
            ("KaplanMeierFitter.fit", "Fit censored durations", "durations; event_observed=None; **kwargs", "KaplanMeierFitter", "km.fit(durations, event_observed=events)"),
            ("KaplanMeierFitter.predict_survival_function", "Estimate survival probabilities", "times", "DataFrame", "km.predict_survival_function(times)"),
            ("CoxPHFitter", "Cox proportional hazards model", "penalizer=0.0; alpha=0.05", "CoxPHFitter", "CoxPHFitter().fit(df, duration_col='time', event_col='event')"),
            ("CoxPHFitter.predict_log_partial_hazard", "Predict linear risk scores", "X", "Series/DataFrame", "cox.predict_log_partial_hazard(X_test)"),
            ("statistics.logrank_test", "Compare two survival curves", "durations_A; durations_B; event_observed_A; event_observed_B; **kwargs", "StatisticalResult", "logrank_test(t1, t2, e1, e2)"),
        )),
        _group("scikit-survival", (
            ("linear_model.CoxPHSurvivalAnalysis", "Cox proportional hazards estimator", "alpha=1.0; n_iter=100; **kwargs", "CoxPHSurvivalAnalysis", "CoxPHSurvivalAnalysis().fit(X, y)"),
            ("ensemble.RandomSurvivalForest", "Random survival forest estimator", "n_estimators=100; max_depth=None; **kwargs", "RandomSurvivalForest", "RandomSurvivalForest(n_estimators=100).fit(X, y)"),
            ("metrics.concordance_index_censored", "Harrell concordance for censored outcomes", "event_indicator; event_time; estimate; tied_tol=1e-8", "tuple(float, int, int, int, int)", "concordance_index_censored(event, time, risk)"),
            ("metrics.cumulative_dynamic_auc", "Time-dependent cumulative/dynamic AUC", "survival_train; survival_test; estimate; times; tied_tol=1e-8", "tuple(ndarray, float)", "cumulative_dynamic_auc(train, test, risk, times)"),
        )),
        _group("torch", (
            ("tensor", "Construct a tensor", "data; dtype=None; device=None; requires_grad=False", "Tensor", "torch.tensor([1.0, 2.0])"),
            ("nn.Module", "Base class for differentiable models", "abstract module interface", "Module", "class Model(torch.nn.Module): ..."),
            ("nn.Module.forward", "Define model computation", "self; *inputs", "Tensor or nested tensors", "return self.layers(x)"),
            ("utils.data.Dataset", "Map-style dataset interface", "__len__ and __getitem__", "Dataset", "class Data(torch.utils.data.Dataset): ..."),
            ("utils.data.DataLoader", "Batch and iterate datasets", "dataset; batch_size=1; shuffle=None; **kwargs", "DataLoader", "DataLoader(dataset, batch_size=32, shuffle=True)"),
            ("optim.AdamW", "Decoupled-weight-decay optimizer", "params; lr=0.001; weight_decay=0.01; **kwargs", "AdamW", "AdamW(model.parameters(), lr=1e-3)"),
            ("optim.lr_scheduler.StepLR", "Step-based learning-rate scheduler", "optimizer; step_size; gamma=0.1; **kwargs", "StepLR", "StepLR(optimizer, step_size=10)"),
            ("autograd.grad", "Compute automatic gradients", "outputs; inputs; grad_outputs=None; **kwargs", "tuple of Tensors", "torch.autograd.grad(loss, model.parameters())"),
            ("save", "Serialize tensors or model state", "obj; f; **kwargs", "None", "torch.save(model.state_dict(), 'model.pt')"),
            ("load", "Load serialized tensors or state", "f; map_location=None; weights_only=True; **kwargs", "Any", "torch.load('model.pt', map_location='cpu', weights_only=True)"),
            ("inference_mode", "Disable gradient tracking", "mode=True", "context manager/decorator", "with torch.inference_mode(): model(x)"),
            ("nn.CrossEntropyLoss", "Multiclass classification loss", "weight=None; ignore_index=-100; **kwargs", "CrossEntropyLoss", "CrossEntropyLoss()(logits, targets)"),
            ("nn.BCEWithLogitsLoss", "Binary/logit classification loss", "weight=None; pos_weight=None; **kwargs", "BCEWithLogitsLoss", "BCEWithLogitsLoss()(logits, targets)"),
            ("nn.MSELoss", "Mean squared error loss", "reduction='mean'", "MSELoss", "MSELoss()(prediction, target)"),
        )),
        _group("torchvision", (
            ("transforms.Compose", "Compose image transforms", "transforms", "Compose", "Compose([Resize((224, 224)), ToTensor()])"),
            ("transforms.ToTensor", "Convert PIL/ndarray images to tensors", "image", "Tensor", "ToTensor()(image)"),
            ("datasets.ImageFolder", "Load class-labeled image directories", "root; transform=None; target_transform=None", "ImageFolder", "ImageFolder('images', transform=transform)"),
            ("models.resnet18", "Construct ResNet-18 without downloading weights", "weights=None; num_classes=1000; **kwargs", "ResNet", "resnet18(weights=None)"),
        )),
        _group("timm", (
            ("create_model", "Construct a timm model", "model_name; pretrained=False; num_classes=-1; **kwargs", "Module", "create_model('resnet18', pretrained=False)"),
            ("model.Model.forward_features", "Return convolutional feature maps", "x", "Tensor", "model.forward_features(x)"),
        )),
        _group("transformers", (
            ("AutoTokenizer.from_pretrained", "Load a tokenizer from a local path", "pretrained_model_name_or_path; **kwargs", "PreTrainedTokenizer", "AutoTokenizer.from_pretrained(path, local_files_only=True)"),
            ("AutoModel.from_pretrained", "Load a local transformer model", "pretrained_model_name_or_path; **kwargs", "PreTrainedModel", "AutoModel.from_pretrained(path, local_files_only=True)"),
            ("AutoImageProcessor.from_pretrained", "Load a local image processor", "pretrained_model_name_or_path; **kwargs", "BaseImageProcessor", "AutoImageProcessor.from_pretrained(path, local_files_only=True)"),
        )),
        _group("tensorflow", (
            ("constant", "Construct a TensorFlow tensor", "value; dtype=None; **kwargs", "Tensor", "tf.constant([[1.0, 2.0]])"),
            ("function", "Compile a Python function as a graph", "func; **kwargs", "Function/decorator", "@tf.function\ndef predict(x): return model(x)"),
            ("keras.Sequential", "Construct a TensorFlow Keras model", "layers=None; name=None", "Sequential", "tf.keras.Sequential([Dense(1)])"),
        )),
        _group("keras", (
            ("Sequential", "Construct a sequential neural network", "layers=None; name=None", "Sequential", "Sequential([Dense(32, activation='relu'), Dense(1)])"),
            ("layers.Dense", "Fully connected layer", "units; activation=None; **kwargs", "Dense", "Dense(16, activation='relu')"),
            ("Model.fit", "Train a Keras model", "x; y=None; batch_size=None; epochs=1; **kwargs", "History", "model.fit(X, y, epochs=10, batch_size=32)"),
            ("Model.predict", "Run Keras inference", "x; batch_size=None; **kwargs", "ndarray", "model.predict(X_test)"),
            ("Model.save", "Save a Keras model", "filepath; **kwargs", "None", "model.save('model.keras')"),
            ("models.load_model", "Load a Keras model", "filepath; **kwargs", "Model", "keras.models.load_model('model.keras')"),
        )),
        _group("torchmetrics", (
            ("classification.BinaryAccuracy", "Stateful binary accuracy metric", "threshold=0.5; **kwargs", "BinaryAccuracy", "BinaryAccuracy()(probabilities, targets)"),
            ("classification.MulticlassAccuracy", "Stateful multiclass accuracy metric", "num_classes; **kwargs", "MulticlassAccuracy", "MulticlassAccuracy(num_classes=3)(pred, y)"),
            ("regression.MeanSquaredError", "Stateful regression MSE metric", "**kwargs", "MeanSquaredError", "MeanSquaredError()(prediction, target)"),
        )),
        _group("opencv-python", (
            ("imread", "Decode an image file", "filename; flags=IMREAD_COLOR", "ndarray", "cv2.imread('image.png')"),
            ("cvtColor", "Convert image color spaces", "src; code; **kwargs", "ndarray", "cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)"),
            ("resize", "Resize an image", "src; dsize; interpolation=INTER_LINEAR", "ndarray", "cv2.resize(image, (224, 224))"),
            ("threshold", "Apply a fixed threshold", "src; thresh; maxval; type", "tuple(float, ndarray)", "cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)"),
            ("GaussianBlur", "Gaussian image smoothing", "src; ksize; sigmaX; **kwargs", "ndarray", "cv2.GaussianBlur(image, (5, 5), 0)"),
        )),
        _group("Pillow", (
            ("Image.open", "Open an image lazily", "fp; mode='r'; formats=None", "Image", "Image.open('image.png')"),
            ("Image.Image.resize", "Resize an image", "size; resample=None; box=None", "Image", "image.resize((224, 224))"),
            ("Image.Image.convert", "Convert image mode", "mode", "Image", "image.convert('RGB')"),
        )),
        _group("scikit-image", (
            ("color.rgb2gray", "Convert RGB to grayscale", "image; **kwargs", "ndarray", "rgb2gray(rgb)"),
            ("filters.gaussian", "Gaussian image smoothing", "image; sigma=1; **kwargs", "ndarray", "gaussian(image, sigma=1)"),
            ("filters.sobel", "Find edges with the Sobel operator", "image; **kwargs", "ndarray", "sobel(gray)"),
            ("measure.regionprops_table", "Measure labeled regions", "label_image; properties; **kwargs", "dict of ndarrays", "regionprops_table(labels, properties=('area',))"),
            ("segmentation.watershed", "Watershed image segmentation", "image; markers=None; mask=None; **kwargs", "ndarray", "watershed(gradient, markers)"),
        )),
        _group("albumentations", (
            ("Compose", "Compose image and mask transforms", "transforms; p=1.0", "Compose", "Compose([HorizontalFlip(p=0.5), Normalize()])"),
            ("HorizontalFlip", "Horizontal image flip", "p=0.5", "HorizontalFlip", "HorizontalFlip(p=0.5)(image=image)"),
        )),
        _group("monai", (
            ("transforms.Compose", "Compose medical-image transforms", "transforms; map_items=True; **kwargs", "Compose", "Compose([LoadImage(), EnsureChannelFirst()])"),
            ("transforms.LoadImage", "Load a medical image", "reader=None; image_only=False; **kwargs", "LoadImage", "LoadImage(image_only=True)"),
            ("transforms.EnsureChannelFirst", "Move or add the channel axis", "input_channel=None; channel_dim=-1", "EnsureChannelFirst", "EnsureChannelFirst()(image)"),
            ("transforms.ScaleIntensity", "Scale image intensity", "minv=0.0; maxv=1.0", "ScaleIntensity", "ScaleIntensity()(image)"),
            ("inferers.sliding_window_inference", "Windowed neural-network inference", "inputs; roi_size; sw_batch_size; predictor; **kwargs", "Tensor", "sliding_window_inference(x, (64, 64), 1, model)"),
        )),
        _group("biopython", (
            ("SeqIO.parse", "Parse sequence records", "handle; format; **kwargs", "iterator of SeqRecord", "SeqIO.parse('sequences.fasta', 'fasta')"),
            ("Seq", "Construct a biological sequence", "sequence", "Seq", "Seq('ATGCTTT')"),
            ("Seq.reverse_complement", "Reverse-complement DNA/RNA", "self", "Seq", "Seq('ATG').reverse_complement()"),
            ("Seq.translate", "Translate nucleotide sequence", "table='Standard'; **kwargs", "Seq", "Seq('ATG').translate()"),
            ("SeqRecord", "Annotated sequence record", "seq; id=''; name=''; description=''", "SeqRecord", "SeqRecord(Seq('ATG'), id='gene')"),
        )),
        _group("anndata", (
            ("AnnData", "Construct an annotated matrix", "X=None; obs=None; var=None; **kwargs", "AnnData", "AnnData(counts, obs=metadata)"),
            ("read_h5ad", "Read an AnnData HDF5 file", "filename; backed=None; **kwargs", "AnnData", "read_h5ad('data.h5ad')"),
            ("write_h5ad", "Write an AnnData HDF5 file", "adata; filename; **kwargs", "None", "write_h5ad(adata, 'data.h5ad')"),
        )),
        _group("scanpy", (
            ("pp.filter_cells", "Filter cells by minimum counts", "adata; min_counts=None; min_genes=None; **kwargs", "AnnData/None", "sc.pp.filter_cells(adata, min_genes=10)"),
            ("pp.filter_genes", "Filter genes by counts or cells", "adata; min_counts=None; min_cells=None; **kwargs", "AnnData/None", "sc.pp.filter_genes(adata, min_cells=3)"),
            ("pp.normalize_total", "Normalize total counts per cell", "adata; target_sum=None; **kwargs", "AnnData/None", "sc.pp.normalize_total(adata, target_sum=1e4)"),
            ("pp.log1p", "Log-transform expression", "adata; **kwargs", "AnnData/None", "sc.pp.log1p(adata)"),
            ("pp.highly_variable_genes", "Annotate highly variable genes", "adata; n_top_genes=None; flavor='seurat'; **kwargs", "AnnData/None", "sc.pp.highly_variable_genes(adata, n_top_genes=100)"),
            ("tl.pca", "Principal-component analysis", "adata; **kwargs", "AnnData/None", "sc.tl.pca(adata, n_comps=20)"),
            ("tl.neighbors", "Construct a neighbor graph", "adata; n_neighbors=15; **kwargs", "AnnData/None", "sc.tl.neighbors(adata, n_neighbors=10)"),
            ("tl.umap", "Compute UMAP coordinates", "adata; **kwargs", "AnnData/None", "sc.tl.umap(adata)"),
            ("tl.rank_genes_groups", "Differential expression ranking", "adata; groupby; method='wilcoxon'; **kwargs", "AnnData/None", "sc.tl.rank_genes_groups(adata, 'condition')"),
        )),
        _group("pydeseq2", (
            ("DeseqDataSet", "Construct a differential-expression dataset", "counts or adata; metadata; design_factors; **kwargs", "DeseqDataSet", "DeseqDataSet(counts=counts, metadata=metadata, design_factors='condition')"),
            ("DeseqDataSet.deseq2", "Fit dispersions and size factors", "self", "DeseqDataSet", "dds.deseq2()"),
            ("DeseqDataSet.results_df", "Differential-expression results", "attribute", "DataFrame", "dds.results_df"),
        )),
        _group("gseapy", (
            ("prerank", "Run preranked gene-set enrichment", "rnk; gene_sets; outdir=None; **kwargs", "Enrichr", "gp.prerank(ranking, gene_sets=gene_sets, outdir=None)"),
            ("enrich", "Run over-representation enrichment", "gene_list; gene_sets; outdir=None; **kwargs", "Enrichr", "gp.enrich(genes, gene_sets=gene_sets, outdir=None)"),
            ("Enrichr.results", "Enrichment result table", "attribute", "DataFrame", "enrichment.results"),
        )),
        _group("pysam", (
            ("VariantFile", "Read and write variant files", "filename; mode='r'; **kwargs", "VariantFile", "VariantFile('variants.vcf')"),
            ("FastaFile", "Random-access indexed FASTA", "filename; **kwargs", "FastaFile", "FastaFile('reference.fa')"),
            ("AlignmentFile", "Read alignment records", "filename; mode='r'; **kwargs", "AlignmentFile", "AlignmentFile('reads.bam', 'rb')"),
        )),
        _group("scikit-bio", (
            ("diversity.alpha_diversity", "Calculate alpha diversity", "metric; counts; taxa=None; **kwargs", "ndarray", "alpha_diversity('shannon', counts)"),
            ("diversity.beta_diversity", "Calculate pairwise beta diversity", "metric; counts; **kwargs", "DistanceMatrix", "beta_diversity('braycurtis', counts)"),
            ("stats.distance.permanova", "Permutation multivariate analysis of variance", "distance_matrix; grouping; permutations=999; **kwargs", "PERMANOVAResults", "permanova(distances, labels)"),
        )),
        _group("rdkit", (
            ("Chem.MolFromSmiles", "Parse a SMILES molecule", "smiles; sanitize=True; **kwargs", "Mol or None", "Chem.MolFromSmiles('CCO')"),
            ("Descriptors.CalcMolDescriptors", "Compute molecular descriptors", "mol; missingVal=None; **kwargs", "dict", "Descriptors.CalcMolDescriptors(mol)"),
            ("Chem.rdFingerprintGenerator.GetMorganGenerator", "Create a Morgan fingerprint generator", "radius=2; fpSize=2048; **kwargs", "FingerprintGenerator64", "GetMorganGenerator(radius=2, fpSize=1024)"),
            ("DataStructs.TanimotoSimilarity", "Tanimoto fingerprint similarity", "fp1; fp2", "float", "TanimotoSimilarity(fp1, fp2)"),
        )),
        _group("networkx", (
            ("Graph", "Construct an undirected graph", "incoming_graph_data=None; **kwargs", "Graph", "Graph()"),
            ("DiGraph", "Construct a directed graph", "incoming_graph_data=None; **kwargs", "DiGraph", "DiGraph()"),
            ("from_numpy_array", "Construct a graph from an adjacency matrix", "A; **kwargs", "Graph", "from_numpy_array(adjacency)"),
            ("degree_centrality", "Compute degree centrality", "G", "dict", "degree_centrality(G)"),
            ("pagerank", "Compute PageRank scores", "G; alpha=0.85; **kwargs", "dict", "pagerank(G)"),
            ("community.louvain_communities", "Detect communities with Louvain", "G; weight='weight'; resolution=1; seed=None", "list of sets", "louvain_communities(G, seed=42)"),
        )),
        _group("torch-geometric", (
            ("data.Data", "Container for graph tensors", "x=None; edge_index=None; **kwargs", "Data", "Data(x=node_features, edge_index=edge_index)"),
            ("nn.GCNConv", "Graph convolution layer", "in_channels; out_channels; **kwargs", "GCNConv", "GCNConv(16, 8)"),
            ("nn.GATConv", "Graph attention layer", "in_channels; out_channels; heads=1; **kwargs", "GATConv", "GATConv(16, 8, heads=4)"),
            ("nn.SAGEConv", "GraphSAGE layer", "in_channels; out_channels; **kwargs", "SAGEConv", "SAGEConv(16, 8)"),
            ("nn.global_mean_pool", "Mean-pool node features per graph", "x; batch", "Tensor", "global_mean_pool(x, batch)"),
        )),
        _group("dgl", (
            ("graph", "Construct a DGL graph", "data; **kwargs", "DGLGraph", "dgl.graph((src, dst), num_nodes=n)"),
            ("nn.GraphConv", "DGL graph convolution", "in_feat; out_feat; **kwargs", "GraphConv", "GraphConv(16, 8)"),
            ("nn.GATConv", "DGL graph attention", "in_feat; out_feat; num_heads=1; **kwargs", "GATConv", "GATConv(16, 8, num_heads=4)"),
            ("nn.SAGEConv", "DGL GraphSAGE", "in_feat; out_feat; aggregator_type='mean'; **kwargs", "SAGEConv", "SAGEConv(16, 8)"),
            ("readout.mean_nodes", "Mean-pool node features", "g; feat", "Tensor", "dgl.mean_nodes(g, feat)"),
        )),
        _group("shap", (
            ("Explainer", "Construct a model explainer", "model; masker=None; algorithm='auto'; **kwargs", "Explainer", "Explainer(model)(X)"),
            ("TreeExplainer", "Tree-specific explainer", "model; data=None; **kwargs", "TreeExplainer", "TreeExplainer(model).shap_values(X)"),
            ("Explanation", "Container for explanation arrays and values", "values; base_values; data; feature_names", "Explanation", "Explanation(values=values, data=X)"),
        )),
        _group("captum", (
            ("attr.IntegratedGradients", "Integrated-gradient attribution", "forward_func", "IntegratedGradients", "IntegratedGradients(model).attribute(x, target=1)"),
            ("attr.Saliency", "Input-gradient saliency", "forward_func", "Saliency", "Saliency(model).attribute(x, target=1)"),
            ("attr.DeepLift", "DeepLIFT input attribution", "model; **kwargs", "DeepLift", "DeepLift(model).attribute(x, target=1)"),
            ("attr.LayerGradCam", "Grad-CAM for a layer", "forward_func; layer; device_ids=None", "LayerGradCam", "LayerGradCam(model, model.layer).attribute(x, target=1)"),
            ("attr.LayerAttribution.interpolate", "Resize layer attributions", "attribute; interpolate_dims", "Tensor", "LayerAttribution.interpolate(attr, (224, 224))"),
        )),
        _group("optuna", (
            ("create_study", "Create a hyperparameter study", "direction='minimize'; sampler=None; **kwargs", "Study", "create_study(direction='maximize')"),
            ("study.Study.optimize", "Run study trials", "objective; n_trials=None; timeout=None; **kwargs", "None", "study.optimize(objective, n_trials=20)"),
            ("trial.Trial.suggest_float", "Sample a floating hyperparameter", "name; low; high; **kwargs", "float", "trial.suggest_float('lr', 1e-5, 1e-1, log=True)"),
            ("trial.Trial.suggest_int", "Sample an integer hyperparameter", "name; low; high; **kwargs", "int", "trial.suggest_int('depth', 2, 10)"),
            ("trial.Trial.suggest_categorical", "Sample a categorical hyperparameter", "name; choices", "Any", "trial.suggest_categorical('kernel', ['rbf', 'linear'])"),
        )),
        _group("pymc", (
            ("Model", "Probabilistic model context", "name=''; **kwargs", "Model", "with pm.Model() as model: ..."),
            ("sample", "Sample posterior distributions", "draws=1000; tune=1000; chains=None; **kwargs", "InferenceData", "pm.sample(draws=500, tune=500, chains=2)"),
        )),
        _group("arviz", (
            ("summary", "Posterior summary table", "data; var_names=None; **kwargs", "DataFrame", "az.summary(idata)"),
            ("rhat", "Rank-normalized R-hat diagnostic", "data; **kwargs", "Dataset", "az.rhat(idata)"),
            ("ess", "Effective sample size diagnostic", "data; **kwargs", "Dataset", "az.ess(idata)"),
        )),
        _group("numpyro", (
            ("sample", "Declare a NumPyro random variable", "key; name; dist; obs=None; **kwargs", "ndarray", "numpyro.sample('y', dist.Normal(mu, sigma), obs=y)"),
            ("infer.MCMC", "Markov-chain Monte Carlo interface", "sampler; num_warmup; num_samples; **kwargs", "MCMC", "MCMC(NUTS(model), num_warmup=200, num_samples=500)"),
            ("infer.MCMC.run", "Run MCMC sampling", "*args; **kwargs", "MCMC", "mcmc.run(random.PRNGKey(0))"),
            ("infer.MCMC.get_samples", "Return posterior samples", "group_by_chain=False", "dict", "samples = mcmc.get_samples()"),
        )),
        _group("mlflow", (
            ("start_run", "Start an experiment run", "experiment_name=None; **kwargs", "Run context", "with mlflow.start_run() as run: ..."),
            ("log_param", "Log a run parameter", "key; value", "None", "mlflow.log_param('learning_rate', 0.01)"),
            ("log_metric", "Log a run metric", "key; value; step=None", "None", "mlflow.log_metric('auc', 0.9)"),
            ("log_artifact", "Log a local artifact", "local_path; artifact_path=None", "None", "mlflow.log_artifact('model.pt')"),
        )),
        _group("wandb", (
            ("init", "Initialize a run", "project=None; name=None; mode=None; **kwargs", "Run", "wandb.init(project='oncoverse', mode='offline')"),
            ("log", "Log metrics or media", "data; step=None; **kwargs", "None", "wandb.log({'auc': 0.9})"),
            ("finish", "Finish the active run", "exit_code=None", "None", "wandb.finish()"),
        )),
        _group("dvc", (
            ("repo.Repo", "Open a DVC repository", "root_dir=None; rev=None; **kwargs", "Repo", "Repo('.').add('data.csv')"),
            ("repo.Repo.add", "Track a local data path", "targets; **kwargs", "None", "repo.add('data.csv')"),
        )),
        _group("fastapi", (
            ("FastAPI", "Create an HTTP application", "title='FastAPI'; **kwargs", "FastAPI", "app = FastAPI(title='OncoVerse')"),
            ("applications.FastAPI.post", "Register an HTTP POST route", "path; **kwargs", "decorator", "@app.post('/predict')"),
        )),
        _group("streamlit", (
            ("write", "Render application output", "*args; unsafe_allow_html=False", "None", "st.write(prediction)"),
        )),
        _group("gradio", (
            ("Interface", "Create a model interface", "fn; inputs; outputs; **kwargs", "Interface", "gr.Interface(fn=predict, inputs='text', outputs='json')"),
        )),
    )
    for entry in group
)

API_BY_PATH = {(entry.package, entry.path): entry for entry in API_CATALOGUE}


def resolve_api(package: str, path: str):
    root = require(package)
    base_name = root.__name__
    parts = path.split(".")
    consumed = 0
    for length in range(1, len(parts) + 1):
        module_name = f"{base_name}.{'.'.join(parts[:length])}"
        try:
            root = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            break
        else:
            consumed = length
    target = root
    for part in parts[consumed:]:
        target = getattr(target, part)
    return target


def verify_api(package: str, path: str) -> APIVerification:
    entry = API_BY_PATH[(package, path)]
    status = inspect_library(package)
    if not status.available:
        return APIVerification(entry, status, False, None, status.detail)
    try:
        target = resolve_api(package, path)
        try:
            signature = str(inspect.signature(target))
        except (TypeError, ValueError):
            signature = None
        return APIVerification(entry, status, True, signature)
    except (OptionalDependencyError, ImportError, AttributeError) as exc:
        return APIVerification(entry, status, False, None, str(exc))


def verify_catalogue(*, available_only: bool = True) -> list[APIVerification]:
    return [verify_api(entry.package, entry.path) for entry in API_CATALOGUE if not available_only or inspect_library(entry.package).available]


def call_api(package: str, path: str, *args, **kwargs):
    return resolve_api(package, path)(*args, **kwargs)


__all__ = ["API_CATALOGUE", "APIEntry", "APIVerification", "API_BY_PATH", "call_api", "resolve_api", "verify_api", "verify_catalogue"]
