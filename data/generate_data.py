import numpy as np
import pandas as pd

def generate_multivariate_series(n_steps=10080, seed=42):
    np.random.seed(seed)
    t = np.arange(n_steps)

    trend = 0.0002 * t
    daily = 2 * np.sin(2 * np.pi * t / 24)
    weekly = 1.5 * np.sin(2 * np.pi * t / 168)

    noise = np.random.normal(0, 0.4, n_steps)

    load = trend + daily + weekly + noise
    temperature = 10 + 8 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 1, n_steps)
    occupancy = ((t % 168) < 120).astype(int)

    df = pd.DataFrame({
        "load": load,
        "temperature": temperature,
        "occupancy": occupancy
    })

    return df
