import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

data = pd.read_csv("ex0428.csv")
data['Difference'] = data['Cross'] - data['Self']
D = data['Difference'].values
n = len(D)
D_bar = np.mean(D)

sigma2 = 20      
delta2 = 100     

# Computing posterior variance and mean
sigma_n2 = 1 / (n / sigma2 + 1 / delta2)
sigma_n = np.sqrt(sigma_n2)
mu_n = sigma_n2 * (n * D_bar / sigma2 + 0 / delta2)  # prior mean = 0

print("Posterior mean (Bayes estimator) μ_n:", mu_n)
print("Posterior standard deviation σ_n:", sigma_n)


mu_vals = np.linspace(mu_n - 4*sigma_n, mu_n + 4*sigma_n, 1000)
posterior_pdf = norm.pdf(mu_vals, loc=mu_n, scale=sigma_n)

plt.plot(mu_vals, posterior_pdf, label='Posterior')
plt.axvline(0, color='red', linestyle='--', label='μ=0')
plt.title('Posterior distribution of μ')
plt.xlabel('μ')
plt.ylabel('Density')
plt.legend()
plt.grid(True)
plt.show()

# Step 6: Compute P(μ > 0)
prob_mu_positive = 1 - norm.cdf(0, loc=mu_n, scale=sigma_n)
print("Posterior probability that μ > 0:", prob_mu_positive)


