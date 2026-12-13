"""Run the PLS correlation plot with a half-size test set.

From the repository root, run:
    pixi run python analysis/explorations/chemical_neural/pls_train_holdout_145strains_20261203/plot_pls_random_half_split.py

For 145 strains, ShuffleSplit rounds a test fraction of 0.5 up to 73.
"""

from plot_pls_random_split_correlations import PROJECT, main


if __name__ == "__main__":
    main(n_test=73, output=PROJECT / "output/pls_random_half_split_145strains")
