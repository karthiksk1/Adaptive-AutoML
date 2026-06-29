# app.py (Full PRO Version)
import streamlit as st
import pandas as pd
import numpy as np
import io
import pickle
import time
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_curve, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score, classification_report
)
from sklearn.utils.multiclass import type_of_target
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="PRO Adaptive ML Trainer", layout="wide")
st.title("PRO — Adaptive ML Trainer (Option C)")

# --------------------
# Utilities
# --------------------
@st.cache_data
def safe_read_file(uploaded_file):
    if uploaded_file.name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    else:
        return pd.read_excel(uploaded_file)

def detect_problem_type_strong(y_series):
    # use sklearn helper + heuristics
    try:
        t = type_of_target(y_series)
    except Exception:
        # fallback heuristics
        if pd.api.types.is_numeric_dtype(y_series) and y_series.nunique() > max(10, 0.1*len(y_series)):
            return "regression"
        return "classification"
    if t in ("continuous", "continuous-multioutput"):
        return "regression"
    # for discrete but many unique -> treat as regression
    if pd.api.types.is_numeric_dtype(y_series) and y_series.nunique() > max(10, 0.1*len(y_series)):
        return "regression"
    return "classification"

def extract_meta_features_safe(X, y):
    # returns dict with fallback values
    meta = {}
    meta['n_samples'] = X.shape[0]
    meta['n_features'] = X.shape[1]
    meta['n_classes'] = len(np.unique(y))
    try:
        probs = np.bincount(y) / len(y)
        meta['class_entropy'] = -np.sum([p*np.log2(p) for p in probs if p>0])
    except Exception:
        meta['class_entropy'] = 0.0
    try:
        meta['mean_skew'] = np.mean([pd.Series(X[:, i]).skew() for i in range(X.shape[1])])
    except Exception:
        meta['mean_skew'] = 0.0
    try:
        meta['mean_kurtosis'] = pd.DataFrame(X).kurtosis().mean()
    except Exception:
        meta['mean_kurtosis'] = 0.0
    meta['attr_to_inst_ratio'] = X.shape[1] / X.shape[0] if X.shape[0] > 0 else 0
    # landmark 1nn (safe)
    try:
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.neighbors import KNeighborsClassifier
        meta['landmark_1nn'] = np.mean(cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)), X, y, cv=min(3, max(2, int(np.min([len(y),3]))))))
    except Exception:
        meta['landmark_1nn'] = 0.0
    return meta

@st.cache_resource
def train_meta_selector():
    # train selector on the 8 datasets (works with openml)
    from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
    from sklearn.datasets import fetch_openml
    datasets = {}
    try:
        datasets = {
            'iris': load_iris(),
            'wine': load_wine(),
            'breast_cancer': load_breast_cancer(),
            'digits': load_digits(),
            'diabetes': fetch_openml(name='diabetes', version=1, as_frame=False),
            'credit_g': fetch_openml(name='credit-g', version=1, as_frame=False),
            'phoneme': fetch_openml(name='phoneme', version=1, as_frame=False),
            'kr_vs_kp': fetch_openml(name='kr-vs-kp', version=1, as_frame=False)
        }
    except Exception:
        # If openml fails (offline), just return None
        return None

    rows = []
    for name, data in datasets.items():
        X = data.data
        y = data.target
        if y.dtype == object:
            y = LabelEncoder().fit_transform(y)
        if X.dtype == object:
            # simple fallback
            X = pd.DataFrame(X).apply(lambda col: pd.factorize(col)[0]).values
        meta = extract_meta_features_safe(X, y)
        # compute accuracies quickly
        try:
            classifiers = {
                'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
                'SVM': make_pipeline(StandardScaler(), SVC()),
                'RF': RandomForestClassifier(n_estimators=50, random_state=42),
                'KNN': make_pipeline(StandardScaler(), KNN())
            }
            accs = {}
            for k, clf in classifiers.items():
                accs[k] = np.mean(cross_val_score(clf, X, y, cv=3))
            best = max(accs, key=accs.get)
        except Exception:
            best = 'RF'
        meta['best_algo_name'] = best
        rows.append(meta)
    dfm = pd.DataFrame(rows).fillna(0)
    feature_cols = ['n_samples','n_features','n_classes','class_entropy','mean_skew','mean_kurtosis','attr_to_inst_ratio','landmark_1nn']
    try:
        sel = RandomForestClassifier(n_estimators=200, random_state=42)
        sel.fit(dfm[feature_cols], dfm['best_algo_name'])
        return sel
    except Exception:
        return None

# --------------------
# UI: Upload & Preprocess
# --------------------
uploaded = st.file_uploader("Upload dataset (CSV or Excel). Last column is target.", type=["csv","xls","xlsx"])
if uploaded is None:
    st.info("Upload a file to begin. The app will auto-detect problem type and adapt.")
    st.stop()

# Load
try:
    df = safe_read_file(uploaded)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head())

# clean & prepare
target_col = df.columns[-1]
df = df.dropna(subset=[target_col])  # drop rows where target missing
# fill numeric X nulls; keep categorical missing as token
X_df = df.iloc[:, :-1].copy()
y_series = df.iloc[:, -1].copy()

X_num = X_df.select_dtypes(include=[np.number]).copy()
X_cat = X_df.select_dtypes(exclude=[np.number]).copy()

if not X_num.empty:
    X_num = X_num.fillna(X_num.mean(numeric_only=True))
if not X_cat.empty:
    X_cat = X_cat.fillna("MISSING_CAT")

if not X_cat.empty:
    # encode categorical with one-hot safely
    try:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_cat_enc = pd.DataFrame(ohe.fit_transform(X_cat), index=X_df.index)
        X_proc = pd.concat([X_num.reset_index(drop=True), X_cat_enc.reset_index(drop=True)], axis=1)
    except Exception:
        # fallback: factorize categories
        X_cat_fac = X_cat.apply(lambda col: pd.factorize(col)[0])
        X_proc = pd.concat([X_num.reset_index(drop=True), X_cat_fac.reset_index(drop=True)], axis=1)
else:
    X_proc = X_num

# Detect problem type robustly
problem_type = detect_problem_type_strong(y_series)
st.info(f"Detected problem type: **{problem_type}** (target: `{target_col}`)")

# Convert target safely
if problem_type == "classification":
    if not pd.api.types.is_numeric_dtype(y_series):
        le = LabelEncoder()
        y_vals = le.fit_transform(y_series.astype(str))
    else:
        # numeric discrete classes - convert to int
        y_vals = y_series.astype(int).values
        le = None
else:
    # regression target -> float
    y_vals = pd.to_numeric(y_series, errors='coerce').astype(float).values
    le = None

# show meta-features and meta-selector prediction
X_vals = X_proc.values
with st.spinner("Extracting meta-features..."):
    meta = extract_meta_features_safe(X_vals, y_vals if problem_type=="classification" else np.array([0 if np.isnan(x) else 0 for x in y_vals]))
    st.json(meta)
    selector = train_meta_selector()
    predicted_selector = None
    if selector is not None:
        try:
            feat_cols = ['n_samples','n_features','n_classes','class_entropy','mean_skew','mean_kurtosis','attr_to_inst_ratio','landmark_1nn']
            predicted_selector = selector.predict(pd.DataFrame([meta])[feat_cols])[0]
            st.success(f"Meta-selector prediction: **{predicted_selector}**")
        except Exception:
            pass

# UI controls
st.sidebar.header("Training options")
test_pct = st.sidebar.slider("Test set (%)", 5, 40, 20, 5)
random_state = int(st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42))
do_outlier_removal = st.sidebar.checkbox("Outlier removal (regression)", value=True)
outlier_z = st.sidebar.slider("Outlier z-threshold", 2.5, 4.0, 3.0, 0.1)
do_oversample = st.sidebar.checkbox("Auto oversample minority class (classification)", value=True)
do_grid = st.sidebar.checkbox("Run hyperparameter tuning (GridSearchCV, slower)", value=False)

# Train/test split
try:
    X_train, X_test, y_train, y_test = train_test_split(X_vals, y_vals, test_size=test_pct/100.0, random_state=random_state)
except Exception as e:
    st.error(f"Failed train/test split: {e}")
    st.stop()

# Outlier removal for regression
if problem_type == "regression" and do_outlier_removal:
    try:
        # compute z-scores of target on training set
        z = np.abs((y_train - np.nanmean(y_train)) / (np.nanstd(y_train) + 1e-9))
        keep = z < outlier_z
        removed = np.sum(~keep)
        if np.sum(keep) < max(5, 0.5*len(y_train)):
            st.warning("Outlier removal would remove most data — skipping removal.")
        else:
            X_train = X_train[keep]
            y_train = y_train[keep]
            st.info(f"Outlier removal: removed {int(removed)} training rows (z>{outlier_z}).")
    except Exception:
        pass

# Simple oversampling (random) for classification
if problem_type == "classification" and do_oversample:
    try:
        unique, counts = np.unique(y_train, return_counts=True)
        min_count = counts.min()
        if min_count == 0:
            st.warning("Some classes have zero instances in train split — consider different split.")
        elif (counts.max() / max(1, min_count)) > 3:
            # oversample minority classes to match median or mean
            from collections import Counter
            cnt = Counter(y_train)
            max_count = int(np.median(list(cnt.values())))
            X_aug = [X_train]
            y_aug = [y_train]
            for cls, c in cnt.items():
                if c < max_count:
                    need = max_count - c
                    idx = np.where(y_train == cls)[0]
                    if len(idx) == 0:
                        continue
                    reps = np.random.choice(idx, size=need, replace=True)
                    X_aug.append(X_train[reps])
                    y_aug.append(y_train[reps])
            if len(X_aug) > 1:
                X_train = np.vstack(X_aug)
                y_train = np.concatenate(y_aug)
                st.info("Performed simple random oversampling on minority classes.")
    except Exception:
        pass

# Models & parameter grids
if problem_type == "classification":
    models = {
        "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                                {"logisticregression__C":[0.01,0.1,1]}),
        "SVM (RBF)": (make_pipeline(StandardScaler(), SVC(probability=True)),
                      {"svc__C":[0.1,1], "svc__gamma":["scale","auto"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42),
                          {"n_estimators":[100,200], "max_depth":[None,10]}),
        "KNN": (make_pipeline(StandardScaler(), KNN()),
                {"kneighborsclassifier__n_neighbors":[3,5,7]})
    }
else:
    models = {
        "Linear Regression": (LinearRegression(), {"fit_intercept":[True,False]}),
        "SVR (RBF)": (make_pipeline(StandardScaler(), SVR()), {"svr__C":[0.1,1], "svr__gamma":["scale"]}),
        "Random Forest Regressor": (RandomForestRegressor(n_estimators=200, random_state=42), {"n_estimators":[100,200], "max_depth":[None,10]}),
        "KNN Regressor": (make_pipeline(StandardScaler(), KNeighborsRegressor()), {"kneighborsregressor__n_neighbors":[3,5,7]})
    }

# TRAINING / TUNING
if st.button("Train & Evaluate (real training on train split)"):
    st.subheader("Training & evaluation")
    progress = st.progress(0)
    status = st.empty()
    trained = {}
    results = {}
    meta_grid_info = {}
    n_models = len(models)
    for i, (name, (model, grid)) in enumerate(models.items(), start=1):
        status.text(f"Training {name} ({i}/{n_models})")
        try:
            if do_grid and grid:
                # small GridSearch
                gs = GridSearchCV(model, param_grid=grid, cv=min(3, max(2, int(len(y_train)/10))), n_jobs=-1, verbose=0)
                gs.fit(X_train, y_train)
                best = gs.best_estimator_
                trained[name] = best
                meta_grid_info[name] = {"best_params": gs.best_params_, "best_score": gs.best_score_}
            else:
                model.fit(X_train, y_train)
                trained[name] = model
        except Exception as e:
            st.error(f"Training failed for {name}: {e}")
            trained[name] = None

        # Evaluate on test set
        try:
            model_eval = trained.get(name)
            preds = model_eval.predict(X_test)
            if problem_type == "classification":
                score = accuracy_score(y_test, preds)
            else:
                score = r2_score(y_test, preds)
            results[name] = float(score)
        except Exception as e:
            results[name] = np.nan
        progress.progress(i/n_models)
    status.text("Training complete.")
    st.success("Training finished.")

    # Show Grid info if any
    if meta_grid_info:
        st.subheader("GridSearch results")
        st.json(meta_grid_info)

    # Results DataFrame
    res_df = pd.DataFrame.from_dict(results, orient="index", columns=[("Accuracy" if problem_type=="classification" else "R2")])
    st.subheader("Test set performance")
    st.table(res_df.style.highlight_max(axis=0, color="lightgreen"))

    # Bar chart
    fig, ax = plt.subplots(figsize=(8,4))
    res_df.sort_values(by=res_df.columns[0], ascending=False).plot(kind="bar", legend=False, ax=ax)
    ax.set_ylabel(res_df.columns[0])
    st.pyplot(fig)

    # pick best
    try:
        best_name = res_df.idxmax().iloc[0]
        best_model = trained.get(best_name)
        st.info(f"Best model: {best_name}")
    except Exception:
        best_name = None
        best_model = None

    # Detailed evaluation
    if best_model is not None:
        st.subheader("Detailed evaluation of best model")
        try:
            preds_test = best_model.predict(X_test)
            if problem_type == "classification":
                cm = confusion_matrix(y_test, preds_test)
                fig2, ax2 = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2)
                ax2.set_xlabel("Predicted")
                ax2.set_ylabel("Actual")
                ax2.set_title(f"Confusion Matrix ({best_name})")
                st.pyplot(fig2)

                # classification report
                try:
                    report = classification_report(y_test, preds_test, output_dict=True, zero_division=0)
                    report_df = pd.DataFrame(report).T
                    st.write("Classification report (per class):")
                    st.dataframe(report_df)
                except Exception:
                    pass

                # ROC if binary
                if len(np.unique(y_test)) == 2:
                    y_prob = None
                    try:
                        y_prob = best_model.predict_proba(X_test)[:,1]
                    except Exception:
                        try:
                            y_prob = best_model.decision_function(X_test)
                            if y_prob.ndim > 1:
                                y_prob = y_prob[:,1]
                        except Exception:
                            y_prob = None
                    if y_prob is not None:
                        fpr, tpr, _ = roc_curve(y_test, y_prob)
                        auc_val = roc_auc_score(y_test, y_prob)
                        fig3, ax3 = plt.subplots()
                        ax3.plot(fpr, tpr, label=f"AUC={auc_val:.3f}")
                        ax3.plot([0,1],[0,1],"--", color="gray")
                        ax3.set_xlabel("FPR"); ax3.set_ylabel("TPR"); ax3.legend()
                        st.pyplot(fig3)
                    else:
                        st.info("ROC not available (model lacks probability/decision_function).")

            else:
                # regression diagnostics
                mae = mean_absolute_error(y_test, preds_test)
                mse = mean_squared_error(y_test, preds_test)
                rmse = np.sqrt(mse)
                r2v = r2_score(y_test, preds_test)
                st.metric("R²", f"{r2v:.4f}")
                st.write({"MAE":float(mae),"MSE":float(mse),"RMSE":float(rmse)})

                # Actual vs Predicted
                fig4, ax4 = plt.subplots()
                ax4.scatter(y_test, preds_test, alpha=0.6)
                ax4.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()],'k--')
                ax4.set_xlabel("Actual"); ax4.set_ylabel("Predicted")
                st.pyplot(fig4)

                # residual distribution
                errors = y_test - preds_test
                fig5, ax5 = plt.subplots()
                sns.histplot(errors, kde=True, ax=ax5)
                ax5.set_title("Residuals distribution")
                st.pyplot(fig5)
        except Exception as e:
            st.error(f"Detailed eval failed: {e}")

    # Feature importance for Random Forests
    try:
        rf = None
        if "Random Forest" in trained and trained["Random Forest"] is not None:
            rf = trained["Random Forest"]
        elif "Random Forest Regressor" in trained and trained["Random Forest Regressor"] is not None:
            rf = trained["Random Forest Regressor"]
        if rf is not None and hasattr(rf, "feature_importances_"):
            importances = rf.feature_importances_
            idx = np.argsort(importances)[::-1][:min(30, len(importances))]
            fig6, ax6 = plt.subplots(figsize=(8, max(3, len(idx)*0.25)))
            ax6.barh(np.arange(len(idx))[::-1], importances[idx][::-1])
            ax6.set_yticks(np.arange(len(idx))[::-1])
            ax6.set_yticklabels([f"f_{i}" for i in idx[::-1]])
            ax6.set_title("Top feature importances (Random Forest)")
            st.pyplot(fig6)
    except Exception as e:
        st.info("Feature importance not available or failed to plot.")

    # Save & download best model
    if best_model is not None:
        try:
            buf = io.BytesIO()
            pickle.dump(best_model, buf)
            buf.seek(0)
            st.download_button("Download best model (pickle)", data=buf, file_name=f"best_model_{best_name}.pkl")
        except Exception as e:
            st.warning(f"Could not prepare model download: {e}")

    # Download predictions & results CSV
    try:
        preds_all = best_model.predict(X_test) if best_model is not None else np.array([])
        out_df = pd.DataFrame({"actual": list(y_test), "predicted": list(preds_all)})
        csv = out_df.to_csv(index=False).encode()
        st.download_button("Download test predictions (CSV)", data=csv, file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.info("Predictions download not available.")

st.write("---")
st.caption("PRO app: automatic detection, tuning, balancing, outlier removal, meta-selector, and model download. Use small datasets with care (adjust test size).")
