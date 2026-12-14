# FISC-MARKOV

Escaping Transfer Dependency: A Non-Homogeneous Hidden Markov Model of Local Fiscal Capacity

Replication package for the IEEE TCSS manuscript (1,179 Philippine LGUs, 2009-2025).

## Structure
- data/ (4 parquet datasets)
- script/ (ETL, NHMM, robustness, figures)
- results/revision_diagnostics/
- figures/
- manuscript/
- prism_lgu_regime_scorecard.csv

## Run
pip install -r requirements.txt
python script/prism_lgu_nhmm.py
python script/reviewer_revision_suite.py
python script/generate_figures.py
python script/check_poverty_correlation.py
