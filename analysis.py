import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.decomposition import PCA
import os
import warnings
import openml

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set seed for reproducibility
np.random.seed(42)

def fetch_if_missing():
    """Ensure datasets are available in the data/ directory."""
    os.makedirs('data', exist_ok=True)
    datasets_info = {
        'tecator': 505,
        'wine': 187,
        'sonar': 40,
        'glass': 41,
        'diabetes': 37,
        'ionosphere': 59
    }
    for name, did in datasets_info.items():
        path = f'data/{name}.csv'
        if not os.path.exists(path):
            print(f"Dataset {name} not found. Fetching from OpenML (ID: {did})...")
            try:
                dataset = openml.datasets.get_dataset(did)
                X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
                df = pd.DataFrame(X)
                df['target'] = y
                df.to_csv(path, index=False)
            except Exception as e:
                print(f"Error fetching {name}: {e}")

def load_and_preprocess(name):
    """Load dataset from CSV and prepare it for binary classification."""
    df = pd.read_csv(f'data/{name}.csv')
    target_col = 'target'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.mean())
    if name == 'tecator':
        y_num = pd.to_numeric(y, errors='coerce')
        y = (y_num > y_num.median()).astype(int)
    elif name == 'wine' or name == 'glass':
        top_class = y.value_counts().idxmax()
        y = (y == top_class).astype(int)
    if not pd.api.types.is_numeric_dtype(y):
        y = pd.Categorical(y).codes
    unique_y = np.unique(y)
    if len(unique_y) > 2:
        y = (y > np.median(y)).astype(int)
    elif len(unique_y) == 2:
        if not (0 in unique_y and 1 in unique_y):
            y = (y == unique_y[1]).astype(int)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y

def sample_surrogate_latent(X, y, params):
    """Sample surrogate latent variables z using truncated normals."""
    mu = np.dot(X, params)
    z = np.zeros_like(mu)
    idx1 = (y == 1)
    a_std1 = (0 - mu[idx1]) / 1.0
    z[idx1] = stats.truncnorm.rvs(a_std1, np.inf, loc=mu[idx1], scale=1.0)
    idx0 = (y == 0)
    b_std0 = (0 - mu[idx0]) / 1.0
    z[idx0] = stats.truncnorm.rvs(-np.inf, b_std0, loc=mu[idx0], scale=1.0)
    return z

def run_analysis():
    fetch_if_missing()
    datasets = ['tecator', 'wine', 'sonar', 'glass', 'diabetes', 'ionosphere']
    results = []
    os.makedirs('figures', exist_ok=True)
    for name in datasets:
        print(f"--- Analyzing Dataset: {name} ---")
        try:
            X, y = load_and_preprocess(name)
            # Use fewer components for smaller datasets to avoid perfect separation
            max_comp = 5 if X.shape[0] < 200 else 10
            n_components = min(max_comp, X.shape[1], int(X.shape[0]/15))
            n_components = max(1, n_components)
            pca = PCA(n_components=n_components)
            X_pca = pca.fit_transform(X)
            X_final = sm.add_constant(X_pca)
            X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.3, random_state=42)
            model = sm.Probit(y_train, X_train)
            res = model.fit(disp=0, method='newton', maxiter=100)
            y_prob = res.predict(X_test)
            # Handle potential NaNs in prediction due to convergence issues
            if np.isnan(y_prob).any():
                y_prob = np.nan_to_num(y_prob, nan=0.5)
            y_pred = (y_prob > 0.5).astype(int)
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) == 2 else np.nan
            f1 = f1_score(y_test, y_pred)
            z = sample_surrogate_latent(X_final, y, res.params)
            epsilon = z - np.dot(X_final, res.params)
            ks_stat, ks_p = stats.kstest(epsilon, 'norm')
            ad_res = stats.anderson(epsilon, 'norm')
            ad_stat = ad_res.statistic
            ad_crit = ad_res.critical_values[2]
            results.append({
                'Dataset': name, 'Accuracy': acc, 'AUC': auc, 'F1': f1,
                'KS_stat': ks_stat, 'KS_p': ks_p, 'AD_stat': ad_stat, 'AD_crit': ad_crit,
                'Gaussian_Assumed': ks_p > 0.05
            })
            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            sns.histplot(epsilon, kde=True, stat="density", color='skyblue', label='Empirical')
            x_range = np.linspace(-4, 4, 100)
            plt.plot(x_range, stats.norm.pdf(x_range), 'r--', label='Theoretical')
            plt.title(f'{name.capitalize()}: Latent Residuals')
            plt.subplot(1, 3, 2)
            stats.probplot(epsilon, dist="norm", plot=plt)
            plt.title(f'Q-Q Plot: {name.capitalize()}')
            plt.subplot(1, 3, 3)
            ecdf = np.sort(epsilon)
            y_ecdf = np.arange(1, len(ecdf) + 1) / len(ecdf)
            plt.plot(stats.norm.cdf(ecdf), y_ecdf, 'b.')
            plt.plot([0, 1], [0, 1], 'r--')
            plt.title(f'P-P Plot: {name.capitalize()}')
            plt.tight_layout()
            plt.savefig(f'figures/{name}_gof.png')
            plt.close()
            print(f"Metrics: Acc={acc:.3f}, AUC={auc:.3f}")
        except Exception as e:
            print(f"Failed to analyze {name}: {e}")
    results_df = pd.DataFrame(results)
    results_df.to_csv('results_table.csv', index=False)
    print("\n--- Final Results Summary ---")
    print(results_df[['Dataset', 'Accuracy', 'AUC', 'KS_p', 'AD_stat', 'AD_crit']])

if __name__ == "__main__":
    run_analysis()
