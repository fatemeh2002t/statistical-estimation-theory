import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

data = np.array([1.53, 1.36, 3.64, 1.18, 1.31,
                 1.59, 1.89, 1.47, 1.25, 2.98])

n = len(data)
theta0 = 4

theta_hat_obs = n / np.sum(np.log(data))
print("Observed MLE:", theta_hat_obs)

I_theta0 = n / theta0**2
var_theta_hat = 1 / I_theta0
se_theta_hat = np.sqrt(var_theta_hat)

wald_stat = (theta_hat_obs - theta0) / se_theta_hat
p_value_wald = 1 - norm.cdf(wald_stat)

print("Wald statistic:", wald_stat)
print("Wald p-value:", p_value_wald)

simulations = 1_000_000

u = np.random.rand(simulations, n)
Y = (1 - u) ** (-1/theta0)

theta_hat_sim = n / np.sum(np.log(Y), axis=1)
p_value_sim = np.mean(theta_hat_sim > theta_hat_obs)

print("Simulation p-value:", p_value_sim)

plt.figure(figsize=(8,5))
plt.hist(theta_hat_sim, bins=100, density=True, alpha=0.5,
         label='Simulated null distribution')

x = np.linspace(min(theta_hat_sim), max(theta_hat_sim), 1000)
plt.plot(x,
         norm.pdf(x, loc=theta0, scale=se_theta_hat),
         linewidth=2,
         label='Normal approximation')

plt.xlabel("MLE θ̂")
plt.ylabel("Density")
plt.title("Null Distribution of MLE vs Normal Approximation")
plt.legend()
plt.show()
