import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

ROLL_NUMBER = 102303033  # <-- put your university roll number here
CSV_PATH = "data.csv"  # data.csv is in the same folder

def get_ar_br(r: int):
    ar = 0.05 * (r % 7)
    br = 0.3 * ((r % 5) + 1)
    return ar, br


def transform_x_to_z(x: np.ndarray, ar: float, br: float):
    return x + ar * np.sin(br * x)


def pdf_model(z: np.ndarray, c: float, lam: float, mu: float):
    return c * np.exp(-lam * (z - mu) ** 2)


def main():
    # 1) Load CSV
    print("Loading data.csv ...")
    df = pd.read_csv(CSV_PATH, encoding="ISO-8859-1")
    # Inspect columns once to find the NO2 column name if needed
    print("Columns:", list(df.columns))
    NO2_COLUMN = "no2"  # change if your column is named differently

    if NO2_COLUMN not in df.columns:
        raise ValueError(
            f"Column '{NO2_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # 2) Extract NO2 as x
    x = df[NO2_COLUMN].dropna().values.astype(float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]  # NO2 should be non-negative
    print(f"Number of NO2 samples: {len(x)}")

    # 3) Compute a_r, b_r from roll number and transform to z
    ar, br = get_ar_br(ROLL_NUMBER)
    print(f"Using roll number: {ROLL_NUMBER}")
    print(f"a_r = {ar:.4f}, b_r = {br:.4f}")

    z = transform_x_to_z(x, ar, br)

    # 4) Empirical density via histogram
    num_bins = 50
    counts, bin_edges = np.histogram(z, bins=num_bins, density=True)
    z_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    empirical_density = counts

    # 5) Fit p_hat(z) = c * exp(-lambda (z - mu)^2)
    c0 = empirical_density.max()
    lam0 = 1e-4
    mu0 = np.mean(z)
    initial_params = [c0, lam0, mu0]
    print("Initial guesses:", initial_params)

    lower_bounds = [0.0, 1e-9, z.min() - 10]
    upper_bounds = [np.inf, np.inf, z.max() + 10]

    popt, pcov = curve_fit(
        pdf_model,
        z_centers,
        empirical_density,
        p0=initial_params,
        bounds=(lower_bounds, upper_bounds),
    )

    c_est, lam_est, mu_est = popt
    print("\nEstimated parameters:")
    print(f"c      = {c_est:.6f}")
    print(f"lambda = {lam_est:.6f}")
    print(f"mu     = {mu_est:.6f}")

    # 6) Check approximate normalization
    z_grid = np.linspace(z.min(), z.max(), 500)
    p_grid = pdf_model(z_grid, c_est, lam_est, mu_est)
    area = np.trapz(p_grid, z_grid)
    print(f"\nApproximate integral of p_hat(z) over data range: {area:.4f}")

    # 7) Plotting
    plt.figure(figsize=(8, 5))
    plt.hist(z, bins=num_bins, density=True, alpha=0.4, label="Empirical density (hist)")
    plt.plot(z_grid, p_grid, "r-", label="Fitted model p_hat(z)")
    plt.xlabel("z")
    plt.ylabel("Density")
    plt.title("Fitted density model on transformed variable z")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
