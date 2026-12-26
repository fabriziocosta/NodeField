# Notebooks

Use the `py312` kernel. There are five maintained notebooks:

1. [Train molecular graphs (ZINC)](01_train_mol.ipynb)
2. [Generate molecular graphs](02_generate_mol.ipynb)
3. [Train artificial graphs](03_train_artificial.ipynb)
4. [Generate artificial graphs](04_generate_artificial.ipynb)
5. [Optimize: needle in the haystack](05_needle_in_haystack.ipynb)

Both train notebooks share the same `GraphStudy`, with independent data,
domain choices, training settings, fit and save cells. Both generation
notebooks load a saved model and render independently evaluated graphs.
The optimization notebook uses `NodeField.optimize()` with a scalar oracle.

Install dependencies using the [main README](../README.md). For ZINC,
use `.artifacts/datasets/zinc/zinc.csv`; the [archived preparation notebook](archive/molecular/01_prepare_zinc.ipynb)
can download or filter the dataset.

Past experiments and redundant workflows, including their saved outputs,
are in [archive](archive/README.md); detailed [experiment reports](../docs/experiments/README.md)
record measurements and protocols.
