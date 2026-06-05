"""
============================================================
Explainable AI System for Transparent Machine Learning Predictions
============================================================
A production-ready, single-file XAI platform built with Streamlit.

Features:
  - Dataset upload, cleaning, preprocessing
  - Multiple ML model training
  - SHAP, LIME, Permutation Importance explainability
  - Fairness analysis (Fairlearn)
  - Counterfactual generation (DiCE-ML)
  - What-If analysis
  - PDF report generation
  - Interactive Plotly dashboards

Author  : XAI Platform
Version : 1.0.0
Python  : 3.12+
Run     : streamlit run app.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import io
import logging
import traceback
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")                    # non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, field_validator
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

# ── Optional heavy dependencies (graceful fallback) ───────────────────────────
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    from fairlearn.metrics import (
        demographic_parity_difference,
        equalized_odds_difference,
        MetricFrame,
    )
    FAIRLEARN_AVAILABLE = True
except ImportError:
    FAIRLEARN_AVAILABLE = False

try:
    import dice_ml
    from dice_ml import Dice
    DICE_AVAILABLE = True
except ImportError:
    DICE_AVAILABLE = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
        TableStyle,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("xai_platform")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 – PYDANTIC MODELS (Validation)                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class DataConfig(BaseModel):
    """Configuration & validation for dataset properties."""
    target_column: str
    test_size: float = 0.2
    random_state: int = 42

    @field_validator("test_size")
    @classmethod
    def test_size_range(cls, v: float) -> float:
        if not 0.1 <= v <= 0.5:
            raise ValueError("test_size must be between 0.1 and 0.5")
        return v


class ModelConfig(BaseModel):
    """Configuration for model training."""
    model_name: str
    hyperparams: Dict[str, Any] = {}

    @field_validator("model_name")
    @classmethod
    def model_name_valid(cls, v: str) -> str:
        allowed = {
            "Logistic Regression", "Decision Tree", "Random Forest",
            "Support Vector Machine", "XGBoost", "LightGBM",
        }
        if v not in allowed:
            raise ValueError(f"model_name must be one of {allowed}")
        return v


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 – DATA PREPROCESSOR                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class DataPreprocessor:
    """
    Handles all data preprocessing steps:
      - Missing value imputation
      - Categorical encoding
      - Numerical scaling
      - Train/test splitting
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.target_encoder: Optional[LabelEncoder] = None

    # ── Imputation ────────────────────────────────────────────────────────────
    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values: median for numeric, mode for categorical."""
        df = df.copy()
        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        return df

    # ── Encoding ─────────────────────────────────────────────────────────────
    def _encode(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode every categorical feature column."""
        df = df.copy()
        for col in self.cat_cols:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen labels gracefully
                    known = set(le.classes_)
                    df[col] = df[col].astype(str).apply(
                        lambda x: x if x in known else le.classes_[0]
                    )
                    df[col] = le.transform(df[col])
        return df

    # ── Scaling ───────────────────────────────────────────────────────────────
    def _scale(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """StandardScale numerical feature columns."""
        df = df.copy()
        if not self.num_cols:
            return df
        valid = [c for c in self.num_cols if c in df.columns]
        if not valid:
            return df
        if fit:
            df[valid] = self.scaler.fit_transform(df[valid])
        else:
            df[valid] = self.scaler.transform(df[valid])
        return df

    # ── Full pipeline ─────────────────────────────────────────────────────────
    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full preprocessing on the entire dataframe.
        Returns X_train, X_test, y_train, y_test as numpy arrays.
        """
        target = self.config.target_column
        df = self._impute(df)

        # Detect feature types (excluding target)
        feature_df = df.drop(columns=[target])
        self.num_cols = feature_df.select_dtypes(include=np.number).columns.tolist()
        self.cat_cols = feature_df.select_dtypes(exclude=np.number).columns.tolist()
        self.feature_names = self.num_cols + self.cat_cols

        # Encode target if needed
        y_raw = df[target]
        if not pd.api.types.is_numeric_dtype(y_raw):
            self.target_encoder = LabelEncoder()
            y = self.target_encoder.fit_transform(y_raw.astype(str))
        else:
            y = y_raw.values

        X = feature_df[self.feature_names].copy()
        X = self._encode(X, fit=True)
        X = self._scale(X, fit=True)

        X_arr = X.values
        return train_test_split(
            X_arr, y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y if len(np.unique(y)) > 1 else None,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor."""
        df = self._impute(df)
        X = df[self.feature_names].copy()
        X = self._encode(X, fit=False)
        X = self._scale(X, fit=False)
        return X.values


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 – MODEL FACTORY                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class ModelFactory:
    """
    Creates scikit-learn compatible estimators based on config.
    Supports: Logistic Regression, Decision Tree, Random Forest, SVM,
              XGBoost (optional), LightGBM (optional).
    """

    @staticmethod
    def build(config: ModelConfig):
        """Instantiate and return the requested model."""
        name = config.model_name
        params = config.hyperparams

        if name == "Logistic Regression":
            return LogisticRegression(
                max_iter=params.get("max_iter", 1000),
                C=params.get("C", 1.0),
                random_state=42,
            )
        elif name == "Decision Tree":
            return DecisionTreeClassifier(
                max_depth=params.get("max_depth", 5),
                random_state=42,
            )
        elif name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                random_state=42,
                n_jobs=-1,
            )
        elif name == "Support Vector Machine":
            return SVC(
                C=params.get("C", 1.0),
                kernel=params.get("kernel", "rbf"),
                probability=True,
                random_state=42,
            )
        elif name == "XGBoost":
            if not XGBOOST_AVAILABLE:
                logger.warning("XGBoost not available; falling back to Random Forest")
                return RandomForestClassifier(n_estimators=100, random_state=42)
            return xgb.XGBClassifier(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", 6),
                learning_rate=params.get("learning_rate", 0.1),
                random_state=42,
                eval_metric="logloss",
                use_label_encoder=False,
            )
        elif name == "LightGBM":
            if not LGBM_AVAILABLE:
                logger.warning("LightGBM not available; falling back to Random Forest")
                return RandomForestClassifier(n_estimators=100, random_state=42)
            return lgb.LGBMClassifier(
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", -1),
                learning_rate=params.get("learning_rate", 0.1),
                random_state=42,
                verbose=-1,
            )
        else:
            raise ValueError(f"Unknown model: {name}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 – MODEL EVALUATOR                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class ModelEvaluator:
    """
    Computes all classification metrics and generates evaluation plots.
    Returns Plotly figures for embedding in Streamlit.
    """

    def __init__(self, model, X_test: np.ndarray, y_test: np.ndarray):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = model.predict(X_test)
        try:
            self.y_prob = model.predict_proba(X_test)[:, 1]
        except AttributeError:
            self.y_prob = None
        self.classes = np.unique(y_test)
        self.binary = len(self.classes) == 2

    # ── Metrics dict ──────────────────────────────────────────────────────────
    def get_metrics(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
        """Return dict of all evaluation metrics."""
        avg = "binary" if self.binary else "weighted"
        metrics: Dict[str, float] = {
            "Accuracy":  round(accuracy_score(self.y_test, self.y_pred), 4),
            "Precision": round(precision_score(self.y_test, self.y_pred, average=avg, zero_division=0), 4),
            "Recall":    round(recall_score(self.y_test, self.y_pred, average=avg, zero_division=0), 4),
            "F1 Score":  round(f1_score(self.y_test, self.y_pred, average=avg, zero_division=0), 4),
        }
        if self.binary and self.y_prob is not None:
            try:
                metrics["ROC-AUC"] = round(roc_auc_score(self.y_test, self.y_prob), 4)
            except Exception:
                metrics["ROC-AUC"] = float("nan")

        # Cross-validation on training set
        try:
            cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring="accuracy")
            metrics["CV Mean Accuracy"] = round(cv_scores.mean(), 4)
            metrics["CV Std"] = round(cv_scores.std(), 4)
        except Exception:
            pass

        return metrics

    # ── Confusion matrix ─────────────────────────────────────────────────────
    def confusion_matrix_fig(self) -> go.Figure:
        """Interactive Plotly confusion matrix heatmap."""
        cm = confusion_matrix(self.y_test, self.y_pred)
        labels = [str(c) for c in self.classes]
        fig = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=labels, y=labels,
            color_continuous_scale="Blues",
            text_auto=True,
            title="Confusion Matrix",
        )
        fig.update_layout(
            title_font_size=18,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # ── ROC curve ─────────────────────────────────────────────────────────────
    def roc_curve_fig(self) -> Optional[go.Figure]:
        """Interactive ROC curve (binary classification only)."""
        if not self.binary or self.y_prob is None:
            return None
        fpr, tpr, _ = roc_curve(self.y_test, self.y_prob)
        auc = roc_auc_score(self.y_test, self.y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                  name=f"ROC (AUC={auc:.3f})",
                                  line=dict(color="#00D4FF", width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  name="Random", line=dict(dash="dash", color="grey")))
        fig.update_layout(
            title="ROC Curve", xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate", title_font_size=18,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # ── Precision-Recall curve ────────────────────────────────────────────────
    def pr_curve_fig(self) -> Optional[go.Figure]:
        """Interactive Precision-Recall curve (binary only)."""
        if not self.binary or self.y_prob is None:
            return None
        prec, rec, _ = precision_recall_curve(self.y_test, self.y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                                  name="PR Curve",
                                  line=dict(color="#FF6B6B", width=2)))
        fig.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall", yaxis_title="Precision",
            title_font_size=18,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 – GLOBAL EXPLAINABILITY (SHAP + Permutation Importance)         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class GlobalExplainer:
    """
    Generates global model explanations using SHAP and
    permutation importance as fallback.
    """

    def __init__(self, model, X_train: np.ndarray, X_test: np.ndarray,
                 feature_names: List[str]):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names
        self.shap_values: Optional[np.ndarray] = None
        self.explainer = None

    # ── SHAP computation ──────────────────────────────────────────────────────
    def compute_shap(self) -> bool:
        """Compute SHAP values. Returns True on success."""
        if not SHAP_AVAILABLE:
            return False
        try:
            # Choose the appropriate SHAP explainer
            if hasattr(self.model, "predict_proba"):
                try:
                    self.explainer = shap.TreeExplainer(self.model)
                    self.shap_values = self.explainer.shap_values(self.X_test)
                except Exception:
                    bg = shap.sample(self.X_train, min(100, len(self.X_train)))
                    self.explainer = shap.KernelExplainer(
                        self.model.predict_proba, bg
                    )
                    self.shap_values = self.explainer.shap_values(
                        self.X_test[:50]
                    )
            else:
                bg = shap.sample(self.X_train, min(100, len(self.X_train)))
                self.explainer = shap.KernelExplainer(self.model.predict, bg)
                self.shap_values = self.explainer.shap_values(self.X_test[:50])
            return True
        except Exception as exc:
            logger.error("SHAP computation failed: %s", exc)
            return False

    # ── SHAP summary plot ─────────────────────────────────────────────────────
    def shap_summary_plot(self) -> Optional[plt.Figure]:
        """Return a matplotlib SHAP beeswarm summary plot."""
        if self.shap_values is None:
            return None
        sv = self.shap_values
        # Handle multi-class (list of arrays)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(
                sv, self.X_test[:len(sv)],
                feature_names=self.feature_names,
                show=False, plot_size=None,
            )
            fig = plt.gcf()
            fig.patch.set_facecolor("#0E1117")
            return fig
        except Exception as exc:
            logger.error("SHAP summary plot error: %s", exc)
            return None

    # ── SHAP bar plot (mean |SHAP|) ───────────────────────────────────────────
    def shap_importance_fig(self) -> Optional[go.Figure]:
        """Return Plotly bar chart of mean absolute SHAP values."""
        if self.shap_values is None:
            return None
        sv = self.shap_values
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        mean_abs = np.abs(sv).mean(axis=0)
        df = pd.DataFrame({
            "Feature": self.feature_names,
            "SHAP Importance": mean_abs,
        }).sort_values("SHAP Importance", ascending=True)
        fig = px.bar(df, x="SHAP Importance", y="Feature",
                     orientation="h", title="SHAP Feature Importance (Mean |SHAP|)",
                     color="SHAP Importance", color_continuous_scale="Tealgrn")
        fig.update_layout(
            title_font_size=17, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(tickfont=dict(size=11)),
        )
        return fig

    # ── Permutation importance ────────────────────────────────────────────────
    def permutation_importance_fig(self, y_test: np.ndarray) -> go.Figure:
        """Permutation importance as a fallback / complementary view."""
        try:
            result = permutation_importance(
                self.model, self.X_test, y_test,
                n_repeats=10, random_state=42, n_jobs=-1,
            )
            df = pd.DataFrame({
                "Feature": self.feature_names,
                "Importance": result.importances_mean,
                "Std": result.importances_std,
            }).sort_values("Importance", ascending=True)
            fig = px.bar(df, x="Importance", y="Feature", orientation="h",
                         error_x="Std",
                         title="Permutation Feature Importance",
                         color="Importance", color_continuous_scale="Oranges")
            fig.update_layout(
                title_font_size=17, showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            return fig
        except Exception as exc:
            logger.error("Permutation importance failed: %s", exc)
            fig = go.Figure()
            fig.add_annotation(text="Permutation importance unavailable",
                                xref="paper", yref="paper", x=0.5, y=0.5,
                                showarrow=False)
            return fig

    # ── Narrative summary ─────────────────────────────────────────────────────
    def generate_narrative(self) -> str:
        """Generate a human-readable explanation of global feature importance."""
        if self.shap_values is not None:
            sv = self.shap_values
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            mean_abs = np.abs(sv).mean(axis=0)
            idx = np.argsort(mean_abs)[::-1]
            top3 = [self.feature_names[i] for i in idx[:3]]
            return (
                f"🔍 **Global Model Insight:** The model relies most heavily on "
                f"**{top3[0]}**, **{top3[1]}**, and **{top3[2]}** when generating "
                f"predictions. These features together explain the majority of the "
                f"model's decision-making behaviour across all samples."
            )
        # Fallback using tree feature importances
        if hasattr(self.model, "feature_importances_"):
            idx = np.argsort(self.model.feature_importances_)[::-1]
            top3 = [self.feature_names[i] for i in idx[:3]]
            return (
                f"🔍 **Global Model Insight (Tree Importance):** The model's top "
                f"predictors are **{top3[0]}**, **{top3[1]}**, and **{top3[2]}**."
            )
        return "🔍 Global feature importance could not be computed for this model."


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 6 – LOCAL EXPLAINABILITY (SHAP + LIME per sample)                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class LocalExplainer:
    """
    Generates per-sample (local) explanations using SHAP and LIME.
    """

    def __init__(self, model, X_train: np.ndarray, feature_names: List[str],
                 class_names: Optional[List[str]] = None):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.class_names = class_names or ["Class 0", "Class 1"]

    # ── SHAP waterfall for one sample ─────────────────────────────────────────
    def shap_local_fig(self, sample: np.ndarray,
                        global_explainer: GlobalExplainer) -> Optional[plt.Figure]:
        """Return a matplotlib SHAP force/waterfall plot for a single sample."""
        if not SHAP_AVAILABLE or global_explainer.explainer is None:
            return None
        try:
            sv = global_explainer.explainer.shap_values(sample.reshape(1, -1))
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            expected = global_explainer.explainer.expected_value
            if isinstance(expected, (list, np.ndarray)):
                expected = expected[1] if len(expected) > 1 else expected[0]
            shap.waterfall_plot(
                shap.Explanation(
                    values=sv[0],
                    base_values=float(expected),
                    data=sample,
                    feature_names=self.feature_names,
                ),
                show=False,
            )
            fig = plt.gcf()
            fig.patch.set_facecolor("#0E1117")
            return fig
        except Exception as exc:
            logger.error("SHAP local plot error: %s", exc)
            return None

    # ── LIME explanation ──────────────────────────────────────────────────────
    def lime_explain(self, sample: np.ndarray) -> Optional[go.Figure]:
        """Return Plotly bar chart of LIME feature contributions."""
        if not LIME_AVAILABLE:
            return None
        try:
            predict_fn = (self.model.predict_proba
                          if hasattr(self.model, "predict_proba")
                          else self.model.predict)
            explainer = LimeTabularExplainer(
                self.X_train,
                feature_names=self.feature_names,
                class_names=self.class_names,
                mode="classification",
                random_state=42,
            )
            exp = explainer.explain_instance(
                sample, predict_fn, num_features=min(10, len(self.feature_names))
            )
            lime_list = exp.as_list()
            features = [item[0] for item in lime_list]
            values   = [item[1] for item in lime_list]
            colors_  = ["#00C49F" if v > 0 else "#FF6B6B" for v in values]
            fig = go.Figure(go.Bar(
                x=values, y=features, orientation="h",
                marker_color=colors_,
            ))
            fig.update_layout(
                title="LIME Local Explanation",
                xaxis_title="Contribution",
                title_font_size=17,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            return fig
        except Exception as exc:
            logger.error("LIME explanation error: %s", exc)
            return None

    # ── Contribution bar chart (always available) ─────────────────────────────
    def contribution_fig(self, sample: np.ndarray,
                          global_explainer: GlobalExplainer) -> go.Figure:
        """
        Simple per-feature contribution bar chart based on SHAP values
        or tree feature importances weighted by sample values.
        """
        contribs: Optional[np.ndarray] = None

        if SHAP_AVAILABLE and global_explainer.explainer is not None:
            try:
                sv = global_explainer.explainer.shap_values(sample.reshape(1, -1))
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                contribs = sv[0]
            except Exception:
                pass

        if contribs is None and hasattr(self.model, "feature_importances_"):
            contribs = self.model.feature_importances_ * sample

        if contribs is None:
            fig = go.Figure()
            fig.add_annotation(text="Local contributions unavailable",
                                xref="paper", yref="paper", x=0.5, y=0.5)
            return fig

        df = pd.DataFrame({
            "Feature": self.feature_names,
            "Contribution": contribs,
        }).sort_values("Contribution", key=abs, ascending=True)

        df["Color"] = df["Contribution"].apply(lambda v: "#00C49F" if v >= 0 else "#FF6B6B")
        fig = go.Figure(go.Bar(
            x=df["Contribution"], y=df["Feature"],
            orientation="h",
            marker_color=df["Color"],
        ))
        fig.update_layout(
            title="Feature Contributions for This Prediction",
            xaxis_title="Contribution (SHAP)",
            title_font_size=17,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # ── Narrative ─────────────────────────────────────────────────────────────
    def generate_narrative(self, sample: np.ndarray,
                            global_explainer: GlobalExplainer,
                            prediction: Any) -> str:
        """Generate a sentence explaining this sample's prediction."""
        contribs = None
        if SHAP_AVAILABLE and global_explainer.explainer is not None:
            try:
                sv = global_explainer.explainer.shap_values(sample.reshape(1, -1))
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                contribs = sv[0]
            except Exception:
                pass

        if contribs is None and hasattr(self.model, "feature_importances_"):
            contribs = self.model.feature_importances_

        if contribs is None:
            return f"🧩 The model predicted **class {prediction}** for this sample."

        top_pos_idx = [i for i in np.argsort(contribs)[::-1] if contribs[i] > 0][:2]
        top_neg_idx = [i for i in np.argsort(contribs) if contribs[i] < 0][:2]

        pos_str = ", ".join([f"**{self.feature_names[i]}**" for i in top_pos_idx]) or "none"
        neg_str = ", ".join([f"**{self.feature_names[i]}**" for i in top_neg_idx]) or "none"

        return (
            f"🧩 **Local Explanation:** The model predicted **class {prediction}** "
            f"for this sample. The prediction was *pushed toward* this class by "
            f"{pos_str}, while {neg_str} pushed *against* this classification."
        )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 7 – DECISION PATH (Tree-based models)                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class DecisionPathExplainer:
    """
    Extracts and visualises the decision path for tree-based models.
    Works with Decision Tree and Random Forest.
    """

    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names

    def get_tree_text(self) -> Optional[str]:
        """Return text representation of Decision Tree rules (max depth 3)."""
        estimator = self.model
        if hasattr(estimator, "estimators_"):      # Random Forest – take first tree
            estimator = estimator.estimators_[0]
        if isinstance(estimator, DecisionTreeClassifier):
            try:
                return export_text(
                    estimator,
                    feature_names=self.feature_names,
                    max_depth=3,
                )
            except Exception:
                return None
        return None

    def path_for_sample(self, sample: np.ndarray) -> Optional[str]:
        """
        Trace the decision path for a single sample through the tree.
        Returns a human-readable description of each decision node.
        """
        estimator = self.model
        if hasattr(estimator, "estimators_"):
            estimator = estimator.estimators_[0]
        if not isinstance(estimator, DecisionTreeClassifier):
            return None

        try:
            tree_ = estimator.tree_
            feature = tree_.feature
            threshold = tree_.threshold
            node_path = estimator.decision_path(sample.reshape(1, -1))
            node_ids = node_path.indices

            steps = []
            for node_id in node_ids[:-1]:        # exclude leaf
                feat_idx = feature[node_id]
                feat_name = self.feature_names[feat_idx]
                thresh = threshold[node_id]
                val = sample[feat_idx]
                direction = "≤" if val <= thresh else ">"
                steps.append(
                    f"  • **{feat_name}** = {val:.3f} {direction} {thresh:.3f}"
                )
            return "\n".join(steps)
        except Exception as exc:
            logger.error("Decision path error: %s", exc)
            return None


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 8 – FAIRNESS ANALYSIS                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class FairnessAnalyzer:
    """
    Evaluates model fairness across a sensitive feature using Fairlearn.
    Falls back to manual group-by metric computation if Fairlearn is absent.
    """

    def __init__(self, model, X_test: np.ndarray, y_test: np.ndarray,
                 feature_names: List[str]):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = feature_names
        self.y_pred = model.predict(X_test)

    def analyze(self, sensitive_col_idx: int) -> Dict[str, Any]:
        """Return fairness metrics for the given sensitive feature column index."""
        sensitive_feature = self.X_test[:, sensitive_col_idx]
        results: Dict[str, Any] = {}

        if FAIRLEARN_AVAILABLE:
            try:
                mf = MetricFrame(
                    metrics={"accuracy": accuracy_score,
                              "precision": lambda y_t, y_p: precision_score(
                                  y_t, y_p, zero_division=0, average="binary"
                                  if len(np.unique(y_t)) == 2 else "weighted"),
                              "recall": lambda y_t, y_p: recall_score(
                                  y_t, y_p, zero_division=0, average="binary"
                                  if len(np.unique(y_t)) == 2 else "weighted")},
                    y_true=self.y_test,
                    y_pred=self.y_pred,
                    sensitive_features=sensitive_feature,
                )
                results["metric_frame"] = mf.by_group
                results["overall"]      = mf.overall

                if len(np.unique(self.y_test)) == 2:
                    results["demographic_parity_diff"] = round(
                        demographic_parity_difference(
                            self.y_test, self.y_pred,
                            sensitive_features=sensitive_feature,
                        ), 4,
                    )
                    results["equalized_odds_diff"] = round(
                        equalized_odds_difference(
                            self.y_test, self.y_pred,
                            sensitive_features=sensitive_feature,
                        ), 4,
                    )
            except Exception as exc:
                logger.error("Fairlearn analysis error: %s", exc)

        # Always compute manual group accuracy
        unique_groups = np.unique(sensitive_feature)
        group_acc: Dict[str, float] = {}
        for g in unique_groups:
            mask = sensitive_feature == g
            if mask.sum() == 0:
                continue
            group_acc[str(round(g, 2))] = round(
                accuracy_score(self.y_test[mask], self.y_pred[mask]), 4
            )
        results["group_accuracy"] = group_acc
        return results

    def fairness_fig(self, results: Dict[str, Any]) -> go.Figure:
        """Plotly bar chart comparing accuracy across sensitive groups."""
        group_acc = results.get("group_accuracy", {})
        if not group_acc:
            fig = go.Figure()
            fig.add_annotation(text="No fairness data", xref="paper",
                                yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig

        fig = go.Figure(go.Bar(
            x=list(group_acc.keys()),
            y=list(group_acc.values()),
            marker_color="#A78BFA",
            text=[f"{v:.1%}" for v in group_acc.values()],
            textposition="auto",
        ))
        fig.update_layout(
            title="Group-wise Accuracy (Fairness View)",
            xaxis_title="Sensitive Feature Group",
            yaxis_title="Accuracy",
            title_font_size=17,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 9 – COUNTERFACTUAL ANALYSIS (DiCE-ML)                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class CounterfactualGenerator:
    """
    Generates counterfactual explanations using DiCE-ML.
    Falls back to a heuristic perturbation approach if DiCE is unavailable.
    """

    def __init__(self, model, X_train: np.ndarray, feature_names: List[str],
                 target_col: str = "target"):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.target_col = target_col

    def generate(self, sample: np.ndarray, desired_class: int,
                 num_cfs: int = 3) -> Optional[pd.DataFrame]:
        """
        Generate counterfactuals for a given sample.
        Returns a DataFrame of counterfactual instances.
        """
        if DICE_AVAILABLE:
            return self._dice_generate(sample, desired_class, num_cfs)
        return self._heuristic_generate(sample, desired_class, num_cfs)

    def _dice_generate(self, sample: np.ndarray, desired_class: int,
                        num_cfs: int) -> Optional[pd.DataFrame]:
        """Use DiCE-ML library for counterfactuals."""
        try:
            y_train = self.model.predict(self.X_train)
            train_df = pd.DataFrame(self.X_train, columns=self.feature_names)
            train_df[self.target_col] = y_train

            d = dice_ml.Data(
                dataframe=train_df,
                continuous_features=self.feature_names,
                outcome_name=self.target_col,
            )
            m = dice_ml.Model(model=self.model, backend="sklearn")
            exp = Dice(d, m, method="random")

            query = pd.DataFrame([sample], columns=self.feature_names)
            dice_exp = exp.generate_counterfactuals(
                query, total_CFs=num_cfs, desired_class=desired_class
            )
            return dice_exp.cf_examples_list[0].final_cfs_df
        except Exception as exc:
            logger.error("DiCE generation failed: %s", exc)
            return self._heuristic_generate(sample, desired_class, num_cfs)

    def _heuristic_generate(self, sample: np.ndarray, desired_class: int,
                              num_cfs: int) -> pd.DataFrame:
        """
        Heuristic fallback: perturb features until the model flips class.
        Returns closest found counterfactuals.
        """
        found: List[np.ndarray] = []
        stds = self.X_train.std(axis=0) + 1e-8
        rng = np.random.default_rng(42)

        for _ in range(5000):
            if len(found) >= num_cfs:
                break
            noise = rng.normal(0, stds * 0.5, size=sample.shape)
            candidate = sample + noise
            pred = self.model.predict(candidate.reshape(1, -1))[0]
            if int(pred) == desired_class:
                found.append(candidate)

        if not found:
            # If no flip found, return slightly perturbed samples anyway
            for _ in range(num_cfs):
                found.append(sample + rng.normal(0, stds * 0.2))

        df = pd.DataFrame(found[:num_cfs], columns=self.feature_names)
        return df

    def cf_display_fig(self, original: np.ndarray,
                        cfs: pd.DataFrame) -> go.Figure:
        """Plotly grouped bar chart comparing original vs counterfactuals."""
        n_features = min(10, len(self.feature_names))
        features = self.feature_names[:n_features]
        orig_vals = original[:n_features]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Original", x=features,
                              y=orig_vals, marker_color="#60A5FA"))
        for i, (_, row) in enumerate(cfs.iterrows()):
            if i >= 3:
                break
            fig.add_trace(go.Bar(
                name=f"CF {i+1}", x=features,
                y=row[features].values,
            ))
        fig.update_layout(
            barmode="group",
            title="Original vs Counterfactual Instances",
            title_font_size=17,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 10 – PDF REPORT GENERATOR                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class PDFReportGenerator:
    """
    Generates a comprehensive PDF report using ReportLab.
    Falls back to a plain-text summary if ReportLab is unavailable.
    """

    def __init__(self, title: str = "XAI Analysis Report"):
        self.title = title
        self.elements: List[Any] = []
        self.styles = getSampleStyleSheet() if REPORTLAB_AVAILABLE else None

    def _heading(self, text: str, level: int = 1) -> None:
        if not REPORTLAB_AVAILABLE:
            return
        style_name = "Heading1" if level == 1 else "Heading2"
        self.elements.append(Paragraph(text, self.styles[style_name]))
        self.elements.append(Spacer(1, 0.1 * inch))

    def _para(self, text: str) -> None:
        if not REPORTLAB_AVAILABLE:
            return
        self.elements.append(Paragraph(text, self.styles["Normal"]))
        self.elements.append(Spacer(1, 0.05 * inch))

    def _table(self, data: List[List[str]], col_widths=None) -> None:
        if not REPORTLAB_AVAILABLE:
            return
        t = Table(data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, 0), 11),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F0F4FF")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#EEF2FF")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ]))
        self.elements.append(t)
        self.elements.append(Spacer(1, 0.2 * inch))

    def _add_mpl_figure(self, fig: plt.Figure) -> None:
        """Convert matplotlib figure to ReportLab Image and add it."""
        if not REPORTLAB_AVAILABLE:
            return
        buf = io.BytesIO()
        fig.savefig(buf, format="PNG", bbox_inches="tight",
                    facecolor="#FFFFFF", dpi=120)
        buf.seek(0)
        img = Image(buf, width=5.5 * inch, height=3.5 * inch)
        self.elements.append(img)
        self.elements.append(Spacer(1, 0.15 * inch))

    def build(self, report_data: Dict[str, Any]) -> bytes:
        """
        Build and return the PDF as bytes.

        report_data keys:
          dataset_shape, column_info, metrics, model_name,
          narrative_global, narrative_local, fairness_results,
          confusion_fig (matplotlib), shap_fig (matplotlib)
        """
        if not REPORTLAB_AVAILABLE:
            # Fallback: plain-text report
            lines = [f"=== {self.title} ===\n"]
            lines.append(f"Model: {report_data.get('model_name', 'N/A')}\n")
            lines.append("\n--- Metrics ---\n")
            for k, v in report_data.get("metrics", {}).items():
                lines.append(f"  {k}: {v}\n")
            lines.append("\n--- Global Explanation ---\n")
            lines.append(report_data.get("narrative_global", "") + "\n")
            lines.append("\n--- Local Explanation ---\n")
            lines.append(report_data.get("narrative_local", "") + "\n")
            return "\n".join(lines).encode()

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=letter,
            rightMargin=0.75 * inch, leftMargin=0.75 * inch,
            topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        )

        # ── Cover ──────────────────────────────────────────────────────────────
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=self.styles["Title"],
            fontSize=24, textColor=colors.HexColor("#1E40AF"),
            spaceAfter=12,
        )
        self.elements.append(Spacer(1, 0.5 * inch))
        self.elements.append(Paragraph(self.title, title_style))
        self.elements.append(Paragraph(
            f"Model: <b>{report_data.get('model_name', 'N/A')}</b>",
            self.styles["Normal"],
        ))
        self.elements.append(Spacer(1, 0.3 * inch))

        # ── Dataset overview ───────────────────────────────────────────────────
        self._heading("1. Dataset Overview")
        shape = report_data.get("dataset_shape", (0, 0))
        self._para(f"Rows: {shape[0]}  |  Columns: {shape[1]}")
        col_info = report_data.get("column_info", {})
        if col_info:
            table_data = [["Column", "Type", "Missing"]]
            for col, info in list(col_info.items())[:20]:
                table_data.append([col, info.get("dtype", ""), str(info.get("missing", 0))])
            self._table(table_data, col_widths=[2.5 * inch, 2 * inch, 1.5 * inch])

        # ── Model performance ──────────────────────────────────────────────────
        self._heading("2. Model Performance Metrics")
        metrics = report_data.get("metrics", {})
        if metrics:
            table_data = [["Metric", "Value"]] + [[k, str(v)] for k, v in metrics.items()]
            self._table(table_data, col_widths=[3 * inch, 2 * inch])

        # ── Confusion matrix ───────────────────────────────────────────────────
        cm_fig = report_data.get("confusion_fig")
        if cm_fig is not None:
            self._heading("3. Confusion Matrix", level=2)
            self._add_mpl_figure(cm_fig)

        # ── Global explanation ─────────────────────────────────────────────────
        self._heading("4. Global Explainability")
        self._para(report_data.get("narrative_global", "Not available."))
        shap_fig = report_data.get("shap_fig")
        if shap_fig is not None:
            self._add_mpl_figure(shap_fig)

        # ── Local explanation ──────────────────────────────────────────────────
        self._heading("5. Local Explainability")
        self._para(report_data.get("narrative_local", "Not available."))

        # ── Fairness ───────────────────────────────────────────────────────────
        fairness = report_data.get("fairness_results")
        if fairness:
            self._heading("6. Fairness Analysis")
            group_acc = fairness.get("group_accuracy", {})
            if group_acc:
                table_data = [["Group", "Accuracy"]] + \
                              [[g, f"{v:.4f}"] for g, v in group_acc.items()]
                self._table(table_data, col_widths=[3 * inch, 2 * inch])
            dpd = fairness.get("demographic_parity_diff")
            if dpd is not None:
                self._para(f"Demographic Parity Difference: <b>{dpd}</b>")
            eod = fairness.get("equalized_odds_diff")
            if eod is not None:
                self._para(f"Equalized Odds Difference: <b>{eod}</b>")

        self.elements.append(PageBreak())
        self._heading("End of Report")
        self._para(
            "Generated by the Explainable AI Platform. "
            "All explanations are model-specific approximations."
        )

        doc.build(self.elements)
        return buf.getvalue()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 11 – STREAMLIT APPLICATION                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class XAIApp:
    """
    Main Streamlit application class.
    Orchestrates all XAI components through a tabbed dashboard.
    """

    # ── Page config & CSS ─────────────────────────────────────────────────────
    @staticmethod
    def _configure_page() -> None:
        st.set_page_config(
            page_title="Explainable AI Platform",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        st.markdown("""
        <style>
        /* ── Google Fonts ────────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

        /* ── Root palette ────────────────────────────────────── */
        :root {
            --bg-deep:    #070B14;
            --bg-card:    #0D1526;
            --bg-hover:   #111D35;
            --accent:     #3B82F6;
            --accent2:    #8B5CF6;
            --accent3:    #06B6D4;
            --success:    #10B981;
            --warning:    #F59E0B;
            --danger:     #EF4444;
            --text-main:  #E2E8F0;
            --text-muted: #94A3B8;
            --border:     rgba(59,130,246,.25);
        }

        /* ── Global background ───────────────────────────────── */
        html, body, [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background: var(--bg-deep) !important;
            color: var(--text-main);
            font-family: 'Space Grotesk', sans-serif;
        }
        [data-testid="stSidebar"] {
            background: var(--bg-card) !important;
            border-right: 1px solid var(--border);
        }

        /* ── Headings ────────────────────────────────────────── */
        h1 { font-size: 2rem !important; font-weight: 700 !important;
             background: linear-gradient(135deg,#3B82F6,#8B5CF6,#06B6D4);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        h2 { color: #93C5FD !important; font-weight: 600 !important; }
        h3 { color: #C4B5FD !important; font-weight: 500 !important; }

        /* ── Metric cards ────────────────────────────────────── */
        [data-testid="stMetric"] {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
            transition: box-shadow .2s;
        }
        [data-testid="stMetric"]:hover {
            box-shadow: 0 0 18px rgba(59,130,246,.35);
        }
        [data-testid="stMetricLabel"]  { color: var(--text-muted) !important; font-size:.85rem; }
        [data-testid="stMetricValue"]  { color: var(--accent)  !important; font-size:1.6rem; font-weight:700; }

        /* ── Tabs ────────────────────────────────────────────── */
        [data-testid="stTabs"] button {
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 500;
            color: var(--text-muted) !important;
            border-radius: 8px 8px 0 0 !important;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: var(--accent) !important;
            border-bottom: 2px solid var(--accent) !important;
        }

        /* ── Buttons ─────────────────────────────────────────── */
        [data-testid="stButton"] > button {
            background: linear-gradient(135deg, var(--accent), var(--accent2));
            color: white; border: none; border-radius: 8px;
            font-weight: 600; padding: 8px 20px;
            transition: opacity .2s, transform .15s;
        }
        [data-testid="stButton"] > button:hover {
            opacity: .88; transform: translateY(-1px);
        }

        /* ── Info / warning banners ──────────────────────────── */
        [data-testid="stInfo"]    { background:#0C2340; border-left:4px solid var(--accent3); border-radius:8px; }
        [data-testid="stWarning"] { background:#2A1900; border-left:4px solid var(--warning);  border-radius:8px; }
        [data-testid="stSuccess"] { background:#052E1C; border-left:4px solid var(--success);  border-radius:8px; }
        [data-testid="stError"]   { background:#2A0505; border-left:4px solid var(--danger);   border-radius:8px; }

        /* ── DataFrame ───────────────────────────────────────── */
        [data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:10px; }

        /* ── Code blocks ─────────────────────────────────────── */
        code { font-family: 'JetBrains Mono', monospace; font-size:.85rem;
               background:#111D35; padding:2px 6px; border-radius:4px; }
        pre  { background:#111D35 !important; border:1px solid var(--border);
               border-radius:8px; padding:12px; }

        /* ── Expander ────────────────────────────────────────── */
        [data-testid="stExpander"] {
            border:1px solid var(--border); border-radius:10px;
            background:var(--bg-card);
        }

        /* ── Hide Streamlit chrome ───────────────────────────── */
        #MainMenu, footer, header { visibility: hidden; }
        </style>
        """, unsafe_allow_html=True)

    # ── Session state init ────────────────────────────────────────────────────
    @staticmethod
    def _init_session() -> None:
        defaults = {
            "df":              None,
            "preprocessor":    None,
            "model":           None,
            "X_train":         None,
            "X_test":          None,
            "y_train":         None,
            "y_test":          None,
            "feature_names":   [],
            "model_name":      None,
            "global_explainer":None,
            "metrics":         None,
            "report_data":     {},
            "trained":         False,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    # ── Sidebar ───────────────────────────────────────────────────────────────
    @staticmethod
    def _render_sidebar() -> Dict[str, Any]:
        """Render sidebar controls and return user config dict."""
        with st.sidebar:
            st.markdown("## 🔍 XAI Platform")
            st.markdown("*Transparent ML Predictions*")
            st.divider()

            st.markdown("### ⚙️ Model Selection")
            available_models = [
                "Logistic Regression", "Decision Tree",
                "Random Forest", "Support Vector Machine",
            ]
            if XGBOOST_AVAILABLE:
                available_models.append("XGBoost")
            if LGBM_AVAILABLE:
                available_models.append("LightGBM")

            model_name = st.selectbox("Algorithm", available_models, index=2)

            st.markdown("### 🎛️ Hyperparameters")
            hyperparams: Dict[str, Any] = {}

            if model_name == "Logistic Regression":
                hyperparams["C"] = st.slider("Regularization C", 0.01, 10.0, 1.0, 0.01)
                hyperparams["max_iter"] = st.slider("Max Iterations", 100, 3000, 1000, 100)

            elif model_name in ("Decision Tree", "Random Forest"):
                hyperparams["max_depth"] = st.slider(
                    "Max Depth (0=unlimited)", 0, 20, 5
                ) or None
                if model_name == "Random Forest":
                    hyperparams["n_estimators"] = st.slider(
                        "No. of Trees", 10, 500, 100, 10
                    )

            elif model_name == "Support Vector Machine":
                hyperparams["C"] = st.slider("C", 0.01, 10.0, 1.0, 0.01)
                hyperparams["kernel"] = st.selectbox(
                    "Kernel", ["rbf", "linear", "poly", "sigmoid"]
                )

            elif model_name in ("XGBoost", "LightGBM"):
                hyperparams["n_estimators"]  = st.slider("Estimators", 10, 500, 100, 10)
                hyperparams["max_depth"]     = st.slider("Max Depth", 1, 15, 6)
                hyperparams["learning_rate"] = st.slider("Learning Rate", 0.001, 0.5, 0.1, 0.001)

            st.divider()
            st.markdown("### 🧪 Data Split")
            test_size    = st.slider("Test Set Size", 0.1, 0.5, 0.2, 0.05)
            random_state = st.slider("Random Seed", 0, 100, 42)

            st.divider()
            # Library availability badges
            st.markdown("### 📦 Library Status")
            badges = {
                "SHAP":      SHAP_AVAILABLE,
                "LIME":      LIME_AVAILABLE,
                "XGBoost":   XGBOOST_AVAILABLE,
                "LightGBM":  LGBM_AVAILABLE,
                "Fairlearn": FAIRLEARN_AVAILABLE,
                "DiCE-ML":   DICE_AVAILABLE,
                "ReportLab": REPORTLAB_AVAILABLE,
            }
            for lib, available in badges.items():
                icon = "✅" if available else "⚠️"
                st.markdown(f"{icon} `{lib}`")

        return {
            "model_name":    model_name,
            "hyperparams":   hyperparams,
            "test_size":     test_size,
            "random_state":  random_state,
        }

    # ── Tab 1: Dataset ────────────────────────────────────────────────────────
    def _tab_dataset(self) -> None:
        st.header("📂 Dataset Overview")

        uploaded = st.file_uploader(
            "Upload CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="Maximum recommended size: 50 MB",
        )

        # Load demo dataset if nothing uploaded
        use_demo = st.checkbox(
            "Use built-in demo dataset (Titanic-style)", value=True
        )

        if uploaded is not None:
            try:
                if uploaded.name.endswith(".csv"):
                    df = pd.read_csv(uploaded)
                else:
                    df = pd.read_excel(uploaded)
                st.session_state["df"] = df
                st.success(f"✅ Uploaded: **{uploaded.name}** — {df.shape[0]} rows × {df.shape[1]} cols")
            except Exception as exc:
                st.error(f"Failed to load file: {exc}")
                return

        elif use_demo:
            df = self._load_demo_dataset()
            st.session_state["df"] = df
            st.info("📌 Using built-in demo dataset (synthetic classification data)")
        else:
            st.warning("⬆️ Please upload a dataset to continue.")
            return

        df = st.session_state["df"]

        # ── Target column selector ────────────────────────────────────────────
        st.subheader("🎯 Target Column")
        target_col = st.selectbox(
            "Select the target/label column",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,
        )
        st.session_state["target_col"] = target_col

        # ── Data summary ──────────────────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows",    df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))
        col4.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.subheader("📋 Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("📊 Statistical Summary")
            st.dataframe(df.describe(include="all").T, use_container_width=True)
        with col_b:
            st.subheader("🔎 Column Types & Missing Values")
            info_df = pd.DataFrame({
                "dtype":   df.dtypes.astype(str),
                "missing": df.isnull().sum(),
                "missing%": (df.isnull().mean() * 100).round(2),
                "unique":  df.nunique(),
            })
            st.dataframe(info_df, use_container_width=True)

        # ── Distribution plots ────────────────────────────────────────────────
        st.subheader("📈 Feature Distributions")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if target_col in num_cols:
            num_cols.remove(target_col)

        if num_cols:
            col_to_plot = st.selectbox("Select feature to plot", num_cols)
            fig = px.histogram(
                df, x=col_to_plot, color=target_col,
                marginal="box", opacity=0.8,
                title=f"Distribution of {col_to_plot} by {target_col}",
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        # ── Correlation heatmap ───────────────────────────────────────────────
        if len(num_cols) >= 2:
            st.subheader("🔥 Correlation Heatmap")
            corr = df[num_cols].corr()
            fig = px.imshow(
                corr, color_continuous_scale="RdBu_r",
                title="Feature Correlation Matrix", text_auto=".2f",
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Train ──────────────────────────────────────────────────────────
    def _tab_train(self, sidebar_cfg: Dict[str, Any]) -> None:
        st.header("🤖 Model Training")

        df = st.session_state.get("df")
        target_col = st.session_state.get("target_col")

        if df is None or target_col is None:
            st.warning("⬆️ Please upload a dataset in the **Dataset** tab first.")
            return

        st.info(f"Target: **{target_col}** | Model: **{sidebar_cfg['model_name']}**")

        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Preprocessing and training…"):
                try:
                    # Validate configs
                    data_cfg  = DataConfig(
                        target_column=target_col,
                        test_size=sidebar_cfg["test_size"],
                        random_state=sidebar_cfg["random_state"],
                    )
                    model_cfg = ModelConfig(
                        model_name=sidebar_cfg["model_name"],
                        hyperparams=sidebar_cfg["hyperparams"],
                    )

                    # Preprocess
                    preprocessor = DataPreprocessor(data_cfg)
                    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

                    # Build & train model
                    model = ModelFactory.build(model_cfg)
                    model.fit(X_train, y_train)

                    # Persist to session state
                    st.session_state.update({
                        "preprocessor":   preprocessor,
                        "model":          model,
                        "X_train":        X_train,
                        "X_test":         X_test,
                        "y_train":        y_train,
                        "y_test":         y_test,
                        "feature_names":  preprocessor.feature_names,
                        "model_name":     sidebar_cfg["model_name"],
                        "trained":        True,
                    })

                    st.success(
                        f"✅ **{sidebar_cfg['model_name']}** trained successfully! "
                        f"Train: {len(X_train)} samples | Test: {len(X_test)} samples"
                    )
                    logger.info("Model '%s' trained. Train=%d Test=%d",
                                sidebar_cfg["model_name"], len(X_train), len(X_test))

                except Exception as exc:
                    st.error(f"Training failed: {exc}")
                    logger.error(traceback.format_exc())
                    return

        if st.session_state["trained"]:
            c1, c2, c3 = st.columns(3)
            c1.metric("Training Samples", len(st.session_state["X_train"]))
            c2.metric("Test Samples",     len(st.session_state["X_test"]))
            c3.metric("Features",         len(st.session_state["feature_names"]))
            st.success(f"🏆 Model **{st.session_state['model_name']}** is ready.")

    # ── Tab 3: Evaluation ─────────────────────────────────────────────────────
    def _tab_evaluation(self) -> None:
        st.header("📊 Model Evaluation")

        if not st.session_state["trained"]:
            st.warning("Train a model first in the **Training** tab.")
            return

        model    = st.session_state["model"]
        X_train  = st.session_state["X_train"]
        X_test   = st.session_state["X_test"]
        y_train  = st.session_state["y_train"]
        y_test   = st.session_state["y_test"]

        evaluator = ModelEvaluator(model, X_test, y_test)
        metrics   = evaluator.get_metrics(X_train, y_train)
        st.session_state["metrics"] = metrics
        st.session_state["report_data"]["metrics"] = metrics
        st.session_state["report_data"]["model_name"] = st.session_state["model_name"]

        # ── Metric cards ───────────────────────────────────────────────────────
        st.subheader("📐 Performance Metrics")
        n = len(metrics)
        cols = st.columns(min(n, 4))
        for i, (k, v) in enumerate(metrics.items()):
            cols[i % 4].metric(k, v)

        # ── Charts ─────────────────────────────────────────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🔲 Confusion Matrix")
            cm_fig = evaluator.confusion_matrix_fig()
            st.plotly_chart(cm_fig, use_container_width=True)
            # Save matplotlib version for PDF
            fig_cm_mpl, ax = plt.subplots(figsize=(5, 4))
            from sklearn.metrics import ConfusionMatrixDisplay
            ConfusionMatrixDisplay.from_predictions(y_test, evaluator.y_pred, ax=ax)
            st.session_state["report_data"]["confusion_fig"] = fig_cm_mpl
            plt.close(fig_cm_mpl)

        with col2:
            roc_fig = evaluator.roc_curve_fig()
            if roc_fig:
                st.subheader("📈 ROC Curve")
                st.plotly_chart(roc_fig, use_container_width=True)

        pr_fig = evaluator.pr_curve_fig()
        if pr_fig:
            st.subheader("📉 Precision-Recall Curve")
            st.plotly_chart(pr_fig, use_container_width=True)

    # ── Tab 4: Global Explainability ──────────────────────────────────────────
    def _tab_global_xai(self) -> None:
        st.header("🌍 Global Explainability")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        X_train       = st.session_state["X_train"]
        X_test        = st.session_state["X_test"]
        y_test        = st.session_state["y_test"]
        feature_names = st.session_state["feature_names"]

        # Compute or reuse cached global explainer
        if st.session_state["global_explainer"] is None:
            with st.spinner("Computing SHAP values (may take a moment)…"):
                ge = GlobalExplainer(model, X_train, X_test, feature_names)
                shap_ok = ge.compute_shap()
                st.session_state["global_explainer"] = ge
                if shap_ok:
                    st.success("✅ SHAP values computed.")
                elif not SHAP_AVAILABLE:
                    st.info("ℹ️ SHAP not installed – showing permutation importance only.")
                else:
                    st.warning("⚠️ SHAP computation failed – falling back to permutation importance.")
        else:
            ge = st.session_state["global_explainer"]

        # ── Narrative ──────────────────────────────────────────────────────────
        st.markdown(ge.generate_narrative())
        st.session_state["report_data"]["narrative_global"] = ge.generate_narrative()

        # ── SHAP importance bar ────────────────────────────────────────────────
        st.subheader("🔵 SHAP Feature Importance")
        shap_imp = ge.shap_importance_fig()
        if shap_imp:
            st.plotly_chart(shap_imp, use_container_width=True)
        else:
            st.info("SHAP importance not available; see permutation importance below.")

        # ── SHAP summary plot ──────────────────────────────────────────────────
        if SHAP_AVAILABLE and ge.shap_values is not None:
            st.subheader("🌊 SHAP Summary Beeswarm")
            with st.spinner("Rendering SHAP summary plot…"):
                shap_fig = ge.shap_summary_plot()
                if shap_fig:
                    st.pyplot(shap_fig, use_container_width=True)
                    st.session_state["report_data"]["shap_fig"] = shap_fig
                    plt.close(shap_fig)

        # ── Permutation importance ─────────────────────────────────────────────
        st.subheader("🔀 Permutation Feature Importance")
        perm_fig = ge.permutation_importance_fig(y_test)
        st.plotly_chart(perm_fig, use_container_width=True)

        # ── Native tree importance (if applicable) ────────────────────────────
        if hasattr(model, "feature_importances_"):
            st.subheader("🌲 Native Tree Feature Importance")
            imp_df = pd.DataFrame({
                "Feature":    feature_names,
                "Importance": model.feature_importances_,
            }).sort_values("Importance", ascending=True)
            fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="Viridis",
                         title="Tree-based Feature Importance")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 5: Local Explainability ───────────────────────────────────────────
    def _tab_local_xai(self) -> None:
        st.header("🔬 Local Explainability")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        X_train       = st.session_state["X_train"]
        X_test        = st.session_state["X_test"]
        y_test        = st.session_state["y_test"]
        feature_names = st.session_state["feature_names"]
        ge            = st.session_state.get("global_explainer")

        if ge is None:
            st.info("Compute global explanations first (Global XAI tab) for richer local explanations.")

        # ── Sample selector ────────────────────────────────────────────────────
        n_test = len(X_test)
        sample_idx = st.slider(
            f"Select a test sample (0 – {n_test - 1})", 0, n_test - 1, 0
        )
        sample    = X_test[sample_idx]
        true_lab  = y_test[sample_idx]
        pred_lab  = model.predict(sample.reshape(1, -1))[0]

        # Show sample values
        col1, col2 = st.columns(2)
        col1.metric("True Label",      str(true_lab))
        col2.metric("Predicted Label", str(pred_lab),
                    delta="Correct ✓" if true_lab == pred_lab else "Wrong ✗",
                    delta_color="normal" if true_lab == pred_lab else "inverse")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(sample.reshape(1, -1))[0]
            proba_df = pd.DataFrame({
                "Class": list(range(len(proba))),
                "Probability": proba,
            })
            fig = px.bar(proba_df, x="Class", y="Probability",
                          title="Prediction Probabilities",
                          color="Probability", color_continuous_scale="Blues",
                          text_auto=".3f")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        # Sample feature values table
        st.subheader("📋 Sample Feature Values")
        sv_df = pd.DataFrame(
            {"Feature": feature_names, "Value": sample}
        )
        st.dataframe(sv_df, use_container_width=True, height=200)

        # ── Explainers ─────────────────────────────────────────────────────────
        local_exp = LocalExplainer(model, X_train, feature_names)

        if ge is not None:
            narrative = local_exp.generate_narrative(sample, ge, pred_lab)
            st.markdown(narrative)
            st.session_state["report_data"]["narrative_local"] = narrative

            st.subheader("📊 Feature Contributions (SHAP)")
            contrib_fig = local_exp.contribution_fig(sample, ge)
            st.plotly_chart(contrib_fig, use_container_width=True)

            if SHAP_AVAILABLE and ge.explainer is not None:
                st.subheader("🌊 SHAP Waterfall Plot")
                with st.spinner("Rendering SHAP waterfall…"):
                    wf_fig = local_exp.shap_local_fig(sample, ge)
                    if wf_fig:
                        st.pyplot(wf_fig, use_container_width=True)
                        plt.close(wf_fig)

        # ── LIME ───────────────────────────────────────────────────────────────
        if LIME_AVAILABLE:
            st.subheader("🍋 LIME Explanation")
            with st.spinner("Running LIME…"):
                lime_fig = local_exp.lime_explain(sample)
                if lime_fig:
                    st.plotly_chart(lime_fig, use_container_width=True)
        else:
            st.info("Install `lime` for LIME explanations.")

        # ── Decision path ──────────────────────────────────────────────────────
        model_name = st.session_state["model_name"]
        if model_name in ("Decision Tree", "Random Forest"):
            st.subheader("🌲 Decision Path")
            dp = DecisionPathExplainer(model, feature_names)
            path_text = dp.path_for_sample(sample)
            if path_text:
                st.markdown(
                    f"**Decision nodes traversed for this sample:**\n\n{path_text}"
                )
            with st.expander("📜 Full Tree Rules (depth ≤ 3)"):
                tree_text = dp.get_tree_text()
                if tree_text:
                    st.code(tree_text, language="text")

    # ── Tab 6: Fairness ───────────────────────────────────────────────────────
    def _tab_fairness(self) -> None:
        st.header("⚖️ Fairness Analysis")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        X_test        = st.session_state["X_test"]
        y_test        = st.session_state["y_test"]
        feature_names = st.session_state["feature_names"]

        st.markdown(
            "Evaluate whether the model treats different demographic groups "
            "equitably. Select a sensitive/protected feature to analyse."
        )

        sensitive_feat = st.selectbox(
            "Sensitive feature", feature_names,
            help="Choose the feature representing a protected attribute (e.g., gender, age group).",
        )
        sensitive_idx = feature_names.index(sensitive_feat)

        if st.button("🔍 Run Fairness Analysis"):
            with st.spinner("Analysing fairness…"):
                analyzer = FairnessAnalyzer(model, X_test, y_test, feature_names)
                results  = analyzer.analyze(sensitive_idx)
                st.session_state["fairness_results"] = results
                st.session_state["report_data"]["fairness_results"] = results

                st.success("Fairness analysis complete.")

                # Metrics summary
                col1, col2 = st.columns(2)
                dpd = results.get("demographic_parity_diff")
                eod = results.get("equalized_odds_diff")
                if dpd is not None:
                    col1.metric("Demographic Parity Diff", f"{dpd:.4f}",
                                 help="Closer to 0 is more fair.")
                if eod is not None:
                    col2.metric("Equalized Odds Diff", f"{eod:.4f}",
                                 help="Closer to 0 is more fair.")

                # Group accuracy chart
                st.subheader("📊 Group-wise Model Performance")
                fair_fig = analyzer.fairness_fig(results)
                st.plotly_chart(fair_fig, use_container_width=True)

                # Fairlearn MetricFrame table
                mf = results.get("metric_frame")
                if mf is not None:
                    st.subheader("📋 Metrics by Group (Fairlearn MetricFrame)")
                    st.dataframe(mf, use_container_width=True)

                # Interpretation
                group_acc = results.get("group_accuracy", {})
                if len(group_acc) >= 2:
                    vals = list(group_acc.values())
                    gap  = max(vals) - min(vals)
                    if gap < 0.05:
                        st.success(f"✅ Accuracy gap across groups: **{gap:.3f}** — model appears fairly balanced.")
                    elif gap < 0.10:
                        st.warning(f"⚠️ Accuracy gap: **{gap:.3f}** — some disparity exists; consider bias mitigation.")
                    else:
                        st.error(f"🚨 Accuracy gap: **{gap:.3f}** — significant bias detected! Mitigation recommended.")

        if not FAIRLEARN_AVAILABLE:
            st.info("Install `fairlearn` for advanced disparity metrics.")

    # ── Tab 7: Counterfactuals ────────────────────────────────────────────────
    def _tab_counterfactuals(self) -> None:
        st.header("🔄 Counterfactual Analysis")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        X_train       = st.session_state["X_train"]
        X_test        = st.session_state["X_test"]
        y_test        = st.session_state["y_test"]
        feature_names = st.session_state["feature_names"]

        st.markdown(
            """
            **Counterfactuals** answer the question: *"What minimal change to this
            sample's features would flip the model's prediction?"*
            """
        )

        n_test     = len(X_test)
        sample_idx = st.slider("Select test sample", 0, n_test - 1, 0, key="cf_slider")
        sample     = X_test[sample_idx]
        pred_lab   = int(model.predict(sample.reshape(1, -1))[0])
        classes    = np.unique(y_test)

        col1, col2 = st.columns(2)
        col1.metric("Current Prediction", pred_lab)
        desired = col2.selectbox(
            "Desired outcome class",
            [c for c in classes if c != pred_lab],
        )
        num_cfs = st.slider("Number of counterfactuals", 1, 5, 3)

        if st.button("✨ Generate Counterfactuals"):
            with st.spinner("Generating counterfactuals…"):
                try:
                    cfgen = CounterfactualGenerator(
                        model, X_train, feature_names
                    )
                    cfs = cfgen.generate(sample, int(desired), num_cfs)
                    if cfs is not None:
                        st.success(f"Generated {len(cfs)} counterfactual(s).")

                        # Comparison table
                        st.subheader("📋 Original vs Counterfactual(s)")
                        orig_row = pd.DataFrame([sample], columns=feature_names)
                        orig_row.insert(0, "Type", "Original")
                        cfs_display = cfs[feature_names].copy()
                        cfs_display.insert(0, "Type",
                                            [f"CF {i+1}" for i in range(len(cfs_display))])
                        combined = pd.concat([orig_row, cfs_display], ignore_index=True)
                        st.dataframe(combined, use_container_width=True)

                        # Visualisation
                        cf_fig = cfgen.cf_display_fig(sample, cfs)
                        st.plotly_chart(cf_fig, use_container_width=True)

                        # Delta table
                        st.subheader("🔀 Feature Changes Required")
                        deltas = cfs[feature_names].values - sample
                        delta_df = pd.DataFrame(
                            deltas, columns=feature_names,
                            index=[f"CF {i+1}" for i in range(len(deltas))]
                        )
                        st.dataframe(delta_df.style.background_gradient(
                            cmap="RdYlGn", axis=None
                        ), use_container_width=True)
                    else:
                        st.error("Could not generate counterfactuals.")
                except Exception as exc:
                    st.error(f"Error: {exc}")
                    logger.error(traceback.format_exc())

        if not DICE_AVAILABLE:
            st.info("Install `dice-ml` for DiCE counterfactuals (heuristic fallback is active).")

    # ── Tab 8: What-If Analysis ───────────────────────────────────────────────
    def _tab_whatif(self) -> None:
        st.header("🧪 What-If Analysis")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        X_test        = st.session_state["X_test"]
        feature_names = st.session_state["feature_names"]
        preprocessor  = st.session_state["preprocessor"]

        st.markdown(
            "Manually adjust feature values and observe how the prediction changes in real time."
        )

        # ── Base sample ───────────────────────────────────────────────────────
        n_test     = len(X_test)
        sample_idx = st.slider("Base sample", 0, n_test - 1, 0, key="wi_slider")
        base       = X_test[sample_idx].copy()

        st.subheader("🎚️ Adjust Feature Values")
        n_features = len(feature_names)
        cols_per_row = 3
        modified   = base.copy()

        for row_start in range(0, n_features, cols_per_row):
            row_feats = feature_names[row_start: row_start + cols_per_row]
            row_vals  = base[row_start: row_start + cols_per_row]
            cols      = st.columns(len(row_feats))
            for col, feat, val in zip(cols, row_feats, row_vals):
                # Infer reasonable slider range from training data
                feat_idx  = feature_names.index(feat)
                col_vals  = X_test[:, feat_idx]
                f_min, f_max = float(col_vals.min()), float(col_vals.max())
                f_range = f_max - f_min or 1.0
                new_val = col.slider(
                    feat,
                    min_value=round(f_min - 0.5 * f_range, 3),
                    max_value=round(f_max + 0.5 * f_range, 3),
                    value=round(float(val), 3),
                    key=f"wi_{feat}",
                )
                modified[feat_idx] = new_val

        # ── Live prediction ───────────────────────────────────────────────────
        pred_modified = model.predict(modified.reshape(1, -1))[0]
        pred_base     = model.predict(base.reshape(1, -1))[0]

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Base Prediction",     str(pred_base))
        c2.metric("Modified Prediction", str(pred_modified),
                   delta="Changed! ⚡" if pred_base != pred_modified else "Same",
                   delta_color="inverse" if pred_base != pred_modified else "off")

        if hasattr(model, "predict_proba"):
            prob_base = model.predict_proba(base.reshape(1, -1))[0]
            prob_mod  = model.predict_proba(modified.reshape(1, -1))[0]
            c3.metric(
                "Confidence Δ",
                f"{prob_mod.max():.3f}",
                delta=f"{prob_mod.max() - prob_base.max():.3f}",
            )

            # Side-by-side probability bars
            n_classes  = len(prob_base)
            comp_df    = pd.DataFrame({
                "Class":    list(range(n_classes)) * 2,
                "Probability": list(prob_base) + list(prob_mod),
                "Version": ["Base"] * n_classes + ["Modified"] * n_classes,
            })
            fig = px.bar(comp_df, x="Class", y="Probability",
                          color="Version", barmode="group",
                          title="Prediction Probability Comparison",
                          color_discrete_sequence=["#60A5FA", "#F472B6"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        # ── Sensitivity plot ──────────────────────────────────────────────────
        st.subheader("📉 Feature Sensitivity (one-at-a-time)")
        sens_feat = st.selectbox("Vary feature", feature_names, key="sens_select")
        feat_idx_s = feature_names.index(sens_feat)
        col_range  = X_test[:, feat_idx_s]
        sweep      = np.linspace(col_range.min(), col_range.max(), 60)
        preds_proba: List[float] = []
        for v in sweep:
            tmp = modified.copy()
            tmp[feat_idx_s] = v
            if hasattr(model, "predict_proba"):
                preds_proba.append(model.predict_proba(tmp.reshape(1, -1))[0].max())
            else:
                preds_proba.append(float(model.predict(tmp.reshape(1, -1))[0]))

        fig = px.line(x=sweep, y=preds_proba,
                       labels={"x": sens_feat, "y": "Max Class Probability"},
                       title=f"Model Sensitivity to **{sens_feat}**")
        fig.update_traces(line_color="#06B6D4", line_width=2.5)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 9: Prediction ─────────────────────────────────────────────────────
    def _tab_predict(self) -> None:
        st.header("🎯 Make Predictions")

        if not st.session_state["trained"]:
            st.warning("Train a model first.")
            return

        model         = st.session_state["model"]
        preprocessor  = st.session_state["preprocessor"]
        feature_names = st.session_state["feature_names"]

        pred_method = st.radio(
            "Input method", ["Manual Entry", "Upload CSV"], horizontal=True
        )

        if pred_method == "Manual Entry":
            st.subheader("✏️ Enter Feature Values")
            X_test    = st.session_state["X_test"]
            n_feats   = len(feature_names)
            cols_per  = 3
            inputs: Dict[str, float] = {}

            for start in range(0, n_feats, cols_per):
                feats = feature_names[start: start + cols_per]
                cols  = st.columns(len(feats))
                for col, feat in zip(cols, feats):
                    fi   = feature_names.index(feat)
                    mean = float(X_test[:, fi].mean())
                    inputs[feat] = col.number_input(feat, value=round(mean, 3), key=f"pred_{feat}")

            if st.button("🔮 Predict"):
                row = np.array([inputs[f] for f in feature_names]).reshape(1, -1)
                pred = model.predict(row)[0]
                st.success(f"**Predicted class: {pred}**")
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(row)[0]
                    fig = px.bar(
                        x=list(range(len(proba))), y=proba,
                        labels={"x": "Class", "y": "Probability"},
                        title="Class Probabilities",
                        color=proba, color_continuous_scale="Blues",
                        text_auto=".3f",
                    )
                    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                       plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)

        else:
            st.subheader("📤 Upload CSV for Batch Prediction")
            up = st.file_uploader("Upload CSV (features only, no target)", type=["csv"])
            if up:
                try:
                    batch_df = pd.read_csv(up)
                    # Keep only known features
                    missing_cols = [f for f in feature_names if f not in batch_df.columns]
                    if missing_cols:
                        st.error(f"Missing columns: {missing_cols}")
                    else:
                        X_batch = preprocessor.transform(batch_df)
                        preds   = model.predict(X_batch)
                        batch_df["Prediction"] = preds
                        if hasattr(model, "predict_proba"):
                            proba = model.predict_proba(X_batch)
                            for i, cls in enumerate(np.unique(preds)):
                                batch_df[f"P(class={cls})"] = proba[:, i]
                        st.success(f"✅ Predicted {len(preds)} rows.")
                        st.dataframe(batch_df, use_container_width=True)
                        csv_bytes = batch_df.to_csv(index=False).encode()
                        st.download_button(
                            "⬇️ Download Predictions CSV",
                            data=csv_bytes,
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                except Exception as exc:
                    st.error(f"Prediction error: {exc}")

    # ── Tab 10: Report ────────────────────────────────────────────────────────
    def _tab_report(self) -> None:
        st.header("📄 PDF Report Generation")

        if not st.session_state["trained"]:
            st.warning("Train a model and run analyses first.")
            return

        df           = st.session_state["df"]
        feature_names = st.session_state["feature_names"]
        report_data  = st.session_state.get("report_data", {})

        st.markdown(
            "Generate a comprehensive PDF report covering dataset statistics, "
            "model performance, explainability insights, and fairness metrics."
        )

        # Build column info for report
        if df is not None:
            col_info = {
                col: {
                    "dtype":   str(df[col].dtype),
                    "missing": int(df[col].isnull().sum()),
                }
                for col in df.columns
            }
            report_data["dataset_shape"] = df.shape
            report_data["column_info"]   = col_info

        report_data["model_name"]      = st.session_state.get("model_name", "Unknown")
        report_data["narrative_global"] = report_data.get("narrative_global", "Not computed.")
        report_data["narrative_local"]  = report_data.get("narrative_local",  "Not computed.")

        if st.button("📥 Generate & Download Report"):
            with st.spinner("Building PDF report…"):
                try:
                    generator = PDFReportGenerator(
                        title="Explainable AI Analysis Report"
                    )
                    pdf_bytes = generator.build(report_data)
                    ext = "pdf" if REPORTLAB_AVAILABLE else "txt"
                    mime = "application/pdf" if REPORTLAB_AVAILABLE else "text/plain"
                    st.download_button(
                        f"⬇️ Download Report ({ext.upper()})",
                        data=pdf_bytes,
                        file_name=f"xai_report.{ext}",
                        mime=mime,
                    )
                    st.success("✅ Report ready for download.")
                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")
                    logger.error(traceback.format_exc())

        if not REPORTLAB_AVAILABLE:
            st.info("Install `reportlab` for PDF export. A plain-text fallback is available.")

        # ── Downloadable results ───────────────────────────────────────────────
        st.subheader("⬇️ Download Processed Data")
        model    = st.session_state["model"]
        X_test   = st.session_state["X_test"]
        y_test   = st.session_state["y_test"]
        preds    = model.predict(X_test)
        out_df   = pd.DataFrame(X_test, columns=feature_names)
        out_df["true_label"]  = y_test
        out_df["prediction"]  = preds
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            for i in range(proba.shape[1]):
                out_df[f"prob_class_{i}"] = proba[:, i]

        st.download_button(
            "⬇️ Test Set with Predictions (CSV)",
            data=out_df.to_csv(index=False).encode(),
            file_name="test_predictions.csv",
            mime="text/csv",
        )

    # ── Demo dataset ─────────────────────────────────────────────────────────
    @staticmethod
    def _load_demo_dataset() -> pd.DataFrame:
        """Generate a synthetic binary classification dataset."""
        rng = np.random.default_rng(42)
        n   = 600

        age          = rng.integers(18, 80, n)
        income       = rng.normal(50000, 15000, n).clip(10000, 120000).astype(int)
        credit_score = rng.integers(300, 850, n)
        loan_amount  = rng.normal(15000, 8000, n).clip(1000, 50000).astype(int)
        employment   = rng.choice(["Employed", "Self-Employed", "Unemployed"], n,
                                   p=[0.65, 0.25, 0.10])
        education    = rng.choice(["High School", "Bachelor", "Master", "PhD"], n,
                                   p=[0.30, 0.40, 0.20, 0.10])
        gender       = rng.choice(["Male", "Female"], n)
        marital      = rng.choice(["Single", "Married", "Divorced"], n,
                                   p=[0.40, 0.45, 0.15])

        # Deterministic target with noise
        score = (
            0.4 * (credit_score - 300) / 550 +
            0.3 * (income - 10000) / 110000 +
            0.2 * (1 - loan_amount / 50000) +
            0.1 * (age / 80) +
            rng.normal(0, 0.08, n)
        )
        target = (score > 0.5).astype(int)

        df = pd.DataFrame({
            "Age":          age,
            "Income":       income,
            "CreditScore":  credit_score,
            "LoanAmount":   loan_amount,
            "Employment":   employment,
            "Education":    education,
            "Gender":       gender,
            "MaritalStatus":marital,
            "Approved":     target,
        })

        # Inject a few missing values
        for col in ["Income", "CreditScore", "Employment"]:
            idx = rng.choice(n, size=int(0.03 * n), replace=False)
            df.loc[idx, col] = np.nan

        return df

    # ── Main entry point ─────────────────────────────────────────────────────
    def run(self) -> None:
        """Launch the Streamlit application."""
        self._configure_page()
        self._init_session()

        # ── Hero header ────────────────────────────────────────────────────────
        st.markdown(
            """
            <div style="text-align:center; padding:1.5rem 0 .5rem 0;">
              <h1 style="font-size:2.4rem; margin-bottom:.2rem;">
                🔍 Explainable AI Platform
              </h1>
              <p style="color:#94A3B8; font-size:1rem; margin:0;">
                Transparent Machine Learning · SHAP · LIME · Fairness · Counterfactuals
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        # ── Sidebar ────────────────────────────────────────────────────────────
        sidebar_cfg = self._render_sidebar()

        # ── Tab navigation ─────────────────────────────────────────────────────
        tabs = st.tabs([
            "📂 Dataset",
            "🤖 Train",
            "📊 Evaluate",
            "🌍 Global XAI",
            "🔬 Local XAI",
            "⚖️ Fairness",
            "🔄 Counterfactuals",
            "🧪 What-If",
            "🎯 Predict",
            "📄 Report",
        ])

        with tabs[0]:  self._tab_dataset()
        with tabs[1]:  self._tab_train(sidebar_cfg)
        with tabs[2]:  self._tab_evaluation()
        with tabs[3]:  self._tab_global_xai()
        with tabs[4]:  self._tab_local_xai()
        with tabs[5]:  self._tab_fairness()
        with tabs[6]:  self._tab_counterfactuals()
        with tabs[7]:  self._tab_whatif()
        with tabs[8]:  self._tab_predict()
        with tabs[9]:  self._tab_report()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ENTRY POINT                                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    app = XAIApp()
    app.run()