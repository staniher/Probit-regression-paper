# Empirical Assessment of the Latent Gaussian Assumption in Probit Regression

## Project Overview
This project provides a comprehensive empirical assessment of the latent Gaussian assumption in Probit regression, with a specific focus on Near-Infrared (NIR) spectroscopy data for food authentication. The study evaluates whether the theoretical unobserved latent variable indeed follows a standard normal distribution in real-world spectroscopic contexts.

## Objectives
- Empirically validate the latent variable distribution in Probit models.
- Analyze the impact of high-dimensional spectral data on probabilistic assumptions.
- Provide a reproducible framework for Goodness-of-Fit (GoF) analysis in chemometrics.

## Finality
The analysis demonstrates that while the Gaussian assumption is generally robust, it exhibits systematic deviations (particularly in the tails) when applied to highly separable datasets like NIR meat spectra (Tecator). This has important implications for model calibration and uncertainty quantification in automated food inspection systems.

## Dataset Case Studies
The study uses 6 diverse datasets fetched from OpenML:
1. **Tecator (NIR Meat Spectra)**
2. **Wine (Chemical Profiling)**
3. **Sonar (Signal Data)**
4. **Glass (Chemical Composition)**
5. **Diabetes (Medical Diagnostics)**
6. **Ionosphere (Radar Data)**

## How it Works
1. **Data Preprocessing:** Standard scaling and PCA-based dimensionality reduction.
2. **Modeling:** Training a Probit regression model using Maximum Likelihood Estimation.
3. **Latent Extraction:** Sampling surrogate latent variables using truncated normal distributions.
4. **Statistical Testing:** Kolmogorov-Smirnov and Anderson-Darling tests compared against theoretical $N(0, 1)$.
5. **Visualization:** Generation of Histogram+KDE, Q-Q, and P-P plots.

## Repository Structure
- `analysis.py`: Main source code for data fetching, modeling, and testing.
- `manuscript.md`: Full academic paper drafting the findings.
- `data/`: Local copies of the datasets in CSV format.
- `figures/`: Generated visual diagnostics for each dataset.
- `results_table.csv`: Consolidated performance and GoF metrics.

## Requirements
- Python 3.x
- pandas, numpy, scikit-learn, statsmodels, scipy, matplotlib, seaborn, openml

## Execution
To reproduce the results, run:
```bash
python3 analysis.py
```
This will regenerate all figures and the results table used in the manuscript.
