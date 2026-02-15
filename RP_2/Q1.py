import numpy as np
import pandas as pd

# Simulation parameters
theta = 2.0
n = 10
Nsim = 100_000
rng = np.random.default_rng(42)

# Simulate samples
samples = rng.exponential(scale=theta, size=(Nsim, n))

# Estimators
theta_hat_mean = samples.mean(axis=1)
theta_tilde_min = n * samples.min(axis=1)
theta_dot_sd = samples.std(axis=1, ddof=1)

estimators = {
    "Sample mean": theta_hat_mean,
    "n * min": theta_tilde_min,
    "Sample SD": theta_dot_sd
}

# Compute bias, absolute bias, and MSE
results = []
for name, est in estimators.items():
    bias = est.mean() - theta
    mse = np.mean((est - theta) ** 2)
    results.append([name, bias, abs(bias), mse])

df = pd.DataFrame(
    results,
    columns=["Estimator", "Bias", "Absolute Bias", "MSE"]
)

print("Results:")
print(df, "\n")

# Find best estimators
best_mse = df.loc[df["MSE"].idxmin()]
best_bias = df.loc[df["Absolute Bias"].idxmin()]

print("Best (minimum MSE):")
print(best_mse, "\n")

print("Best (minimum bias):")
print(best_bias)
