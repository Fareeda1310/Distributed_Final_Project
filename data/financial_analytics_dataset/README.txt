FINANCIAL ANALYTICS DATASET PACKAGE
====================================

This package contains clean, synthetic data for the Distributed Computing
course project. It is one coherent financial-investment theme, with separate
files for the three computational problems.

FILES
-----
1) investors.csv
   100,000 synthetic investors. Use the six numeric columns below as K-Means
   features: age, annual_income_usd, investment_amount_usd,
   risk_tolerance_score, investment_experience_score, financial_goal_score.
   Exclude investor_id (identifier) and reference_segment (validation label)
   from the K-Means input. Standardize features before Euclidean distances,
   because their numeric scales differ.

2) network_nodes.csv
   20,000 graph nodes mapped to investor IDs 1..20,000.

3) network_edges.csv
   100,000 unique undirected edges. source and target are node IDs.
   relationship_strength is an optional edge weight. A ring backbone ensures
   the undirected graph is connected. For BFS/shortest path, treat each edge
   as unweighted. Document consistently how undirected edges are represented
   for PageRank and degree centrality.

4) market_daily_returns.csv
   1,000 business days of synthetic daily decimal returns for 30 assets.
   Example: 0.01 means +1% daily return.

5) market_asset_parameters.csv
   30 assets with annual expected return, annualized volatility, initial price,
   sector, and portfolio weight. Portfolio weights sum to 1. Use these to
   generate random market scenarios in Monte Carlo. Document the simulation
   horizon and annualization assumptions.

SUGGESTED EXPERIMENT SIZES
--------------------------
K-Means: 10K and 100K rows; generate/sample 1M rows for the required 1M test.
Graph: 5K, 10K, 20K nodes with corresponding edge subsets.
Monte Carlo: 100K, 1M, 10M simulations; start at 100K and scale up.
Run all three execution modes on identical inputs and parameters.

IMPORTANT
---------
All records are synthetic, not real customers or investment advice.
The CSVs are generated without missing values or duplicate primary records.
This package supplies data only; each member still implements their engine.
