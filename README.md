<div align="center">

# 📊 Crypto Market Sentiment vs Trader Performance Analysis

### Decoding the Relationship Between Bitcoin Fear & Greed and Real Trader Profitability

*A comprehensive Data Science project analyzing Hyperliquid trading data against the Bitcoin Fear & Greed Index to uncover behavioral, statistical, and financial insights for smarter crypto trading strategies.*

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Viz-4C72B0?style=for-the-badge)

![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)
![Maintenance](https://img.shields.io/badge/Maintained-Yes-brightgreen?style=flat-square)
![PRs](https://img.shields.io/badge/PRs-Welcome-orange?style=flat-square)
![Data Science](https://img.shields.io/badge/Domain-FinTech%20%2F%20Crypto%20Analytics-blueviolet?style=flat-square)

<br/>

**[Overview](#-project-overview) • [Datasets](#-dataset-overview) • [Workflow](#-project-workflow) • [Installation](#️-installation-guide) • [Insights](#-business-insights) • [Findings](#-key-findings) • [Author](#-author-information)**

</div>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Objectives](#-objectives)
- [Dataset Overview](#-dataset-overview)
- [Project Architecture](#-project-architecture)
- [Project Workflow](#-project-workflow)
- [Repository Structure](#-repository-structure)
- [Installation Guide](#️-installation-guide)
- [Methodology](#-methodology)
- [Data Cleaning Process](#-data-cleaning-process)
- [Feature Engineering](#-feature-engineering)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Charts Generated](#-charts-generated)
- [Statistical Analysis](#-statistical-analysis)
- [Business Insights](#-business-insights)
- [Key Findings](#-key-findings)
- [Recommendations](#-recommendations)
- [Future Improvements](#-future-improvements)
- [Project Highlights](#-project-highlights)
- [Tech Stack](#️-tech-stack)
- [How to Clone](#-how-to-clone)
- [How to Run](#️-how-to-run)
- [Output Files](#-output-files)
- [Screenshots](#-screenshots)
- [GitHub Repository Features](#-github-repository-features)
- [Contribution Guidelines](#-contribution-guidelines)
- [License](#-license)
- [Author Information](#-author-information)
- [Acknowledgements](#-acknowledgements)

---

## 🎯 Project Overview

The cryptocurrency market is one of the most **sentiment-driven financial markets** in the world. Emotions like **Fear** and **Greed** often influence trading decisions more than fundamentals or technical indicators.

This project investigates whether **Bitcoin market sentiment** — as measured by the **Fear & Greed Index** — has a measurable, statistically significant relationship with **trader performance** on the **Hyperliquid** decentralized exchange.

By merging historical sentiment data with granular trade-level execution data, this analysis explores how emotional market states correlate with:

- 💰 Profitability (Closed PnL)
- 📈 Trading Volume & Position Sizing
- 🎯 Win Rates
- ⏰ Trading Behavior (time-of-day, day-of-week patterns)
- ⚖️ Risk Exposure

> **In short:** Does trading with the crowd's fear or against it actually pay off?

---

## 💼 Business Problem

Retail and institutional traders alike often struggle to answer a fundamental question:

> *"Should my trading strategy adapt based on overall market sentiment?"*

Without empirical evidence, traders rely on intuition or anecdotal advice ("buy the fear, sell the greed") without knowing whether such heuristics hold up statistically on real execution data.

This project addresses that gap by providing **data-backed evidence** — using real trade records rather than theoretical price simulations — to determine whether sentiment regimes are a meaningful signal for trading strategy design and risk management.

---

## 🎯 Objectives

| # | Objective |
|---|-----------|
| 1 | Quantify the relationship between market sentiment and trader profitability |
| 2 | Identify behavioral patterns (volume, frequency, direction) across sentiment regimes |
| 3 | Determine which sentiment states are associated with higher win rates |
| 4 | Analyze risk exposure and drawdown patterns during Extreme Fear vs Extreme Greed |
| 5 | Engineer time-based features to detect temporal trading patterns |
| 6 | Deliver actionable, statistically grounded trading recommendations |
| 7 | Produce a fully reproducible, professional-grade analytics pipeline |

---

## 🗂️ Dataset Overview

This project merges two real-world datasets on a common time axis.

### 1️⃣ Bitcoin Fear & Greed Index

Captures the daily emotional state of the Bitcoin market on a scale from *Extreme Fear* to *Extreme Greed*.

| Column | Description |
|---|---|
| `timestamp` | Unix timestamp of the reading |
| `value` | Numeric sentiment score (0–100) |
| `classification` | Sentiment label (e.g., Extreme Fear, Fear, Neutral, Greed, Extreme Greed) |
| `date` | Human-readable date |

### 2️⃣ Hyperliquid Historical Trader Data

Granular, trade-level execution data sourced from the Hyperliquid decentralized perpetuals exchange.

| Column | Description |
|---|---|
| `account` | Trader wallet/account identifier |
| `coin` | Traded asset symbol |
| `execution_price` | Price at which the trade executed |
| `size_tokens` | Position size in tokens |
| `size_usd` | Position size in USD |
| `side` | Buy / Sell |
| `timestamp_ist` | Trade timestamp (IST) |
| `start_position` | Position size before the trade |
| `direction` | Trade direction (Long/Short/Open/Close) |
| `closed_pnl` | Realized profit or loss on the trade |
| `transaction_hash` | On-chain transaction hash |
| `order_id` | Unique order identifier |
| `crossed` | Whether the order crossed the spread (taker) |
| `fee` | Transaction fee paid |
| `trade_id` | Unique trade identifier |
| `timestamp` | Unix timestamp of execution |

<details>
<summary><strong>📎 Click to view dataset merge strategy</strong></summary>

<br/>

The two datasets are merged on a **normalized date key**, derived by converting both `timestamp` fields into a common `date` format (UTC-aligned). Each trade record is joined with the sentiment classification and score that was active on its trade date, producing a unified `final_dataset.csv` used for all downstream analysis.

</details>

---

## 🏗️ Project Architecture

```
┌─────────────────────┐      ┌──────────────────────┐
│  Fear & Greed Index  │      │ Hyperliquid Trade Log │
│      (Dataset 1)      │      │      (Dataset 2)      │
└──────────┬───────────┘      └───────────┬───────────┘
           │                              │
           ▼                              ▼
   ┌───────────────┐              ┌───────────────┐
   │  Data Cleaning │              │  Data Cleaning │
   └───────┬───────┘              └───────┬───────┘
           │                              │
           ▼                              ▼
   ┌───────────────────────────────────────────┐
   │         Feature Engineering Layer          │
   │  (PnL, Win Flag, Trade Hour, Day, Month)   │
   └────────────────────┬────────────────────────┘
                         ▼
              ┌─────────────────────┐
              │   Dataset Merging    │
              │  (final_dataset.csv) │
              └──────────┬───────────┘
                         ▼
        ┌────────────────────────────────┐
        │   Exploratory Data Analysis     │
        │  + Statistical Testing + Viz    │
        └────────────────┬─────────────────┘
                         ▼
        ┌────────────────────────────────┐
        │  Business Insights & Reporting  │
        └────────────────────────────────┘
```

---

## 🔄 Project Workflow

| Stage | Description |
|---|---|
| **1. Data Loading** | Import raw CSVs into Pandas DataFrames |
| **2. Data Understanding** | Inspect shape, dtypes, nulls, and distributions |
| **3. Data Cleaning** | Handle missing values, duplicates, and inconsistent formats |
| **4. Data Preprocessing** | Convert timestamps, normalize columns, align time zones |
| **5. Feature Engineering** | Create PnL, Win Flag, Trade Hour, Day of Week, Trade Month |
| **6. Dataset Merging** | Join sentiment and trade data on aligned date keys |
| **7. Exploratory Data Analysis** | Visualize distributions, trends, and relationships |
| **8. Trader Performance Analysis** | Evaluate profitability, win rate, and volume by trader/sentiment |
| **9. Market Sentiment Analysis** | Study frequency and impact of each sentiment class |
| **10. Statistical Summary** | Compute descriptive statistics and correlation analysis |
| **11. Business Insights** | Translate findings into practical trading takeaways |
| **12. Recommendations** | Provide strategy-level, data-backed recommendations |

---

## 📁 Repository Structure

```
Crypto_Sentiment_Analysis/
│
├── data/
│   ├── raw/
│   │   ├── fear_greed_index.csv        # Raw sentiment data
│   │   └── historical_data.csv         # Raw Hyperliquid trade data
│   │
│   └── processed/
│       ├── fear_cleaned.csv            # Cleaned sentiment dataset
│       ├── trade_cleaned.csv           # Cleaned trade dataset
│       └── final_dataset.csv           # Fully merged, feature-engineered dataset
│
├── notebooks/
│   └── sentiment_analysis.ipynb        # End-to-end analysis notebook
│
├── reports/
│   ├── images/                         # Exported chart images
│   ├── summary_statistics.csv          # Descriptive statistics export
│   ├── project_summary.csv             # High-level summary metrics
│   └── Final_Report.pdf                # Formatted final report
│
├── README.md                           # Project documentation (this file)
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Ignored files/folders
└── LICENSE                             # MIT License
```

---

## ⚙️ Installation Guide

### ✅ Prerequisites

- Python 3.10 or higher
- pip / conda package manager
- Git

### 🐍 Virtual Environment Setup

<details>
<summary><strong>Using venv (recommended)</strong></summary>

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

</details>

<details>
<summary><strong>Using Conda</strong></summary>

```bash
conda create -n crypto-sentiment python=3.10 -y
conda activate crypto-sentiment
```

</details>

### 📦 Required Libraries

```bash
pip install -r requirements.txt
```

**`requirements.txt`**

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
notebook>=7.0.0
scipy>=1.10.0
```

### ▶️ Running the Notebook

```bash
jupyter notebook notebooks/sentiment_analysis.ipynb
```

Or launch JupyterLab:

```bash
jupyter lab
```

---

## 🔬 Methodology

This project follows a structured, reproducible data science pipeline grounded in standard **CRISP-DM** principles — Business Understanding, Data Understanding, Data Preparation, Modeling/Analysis, Evaluation, and Deployment (reporting).

All transformations are performed using **Pandas** and **NumPy**, with statistical validation performed prior to drawing conclusions, ensuring insights are grounded in evidence rather than assumption.

---

## 🧹 Data Cleaning Process

| Step | Action Taken |
|---|---|
| Missing Values | Identified and handled via drop/impute strategies depending on column relevance |
| Duplicate Records | Detected and removed duplicate trade entries |
| Timestamp Standardization | Converted Unix timestamps to consistent datetime objects |
| Data Type Correction | Cast numeric columns (`size_usd`, `closed_pnl`, `fee`) to proper float types |
| Outlier Review | Flagged extreme PnL/size values for review during EDA |
| Column Normalization | Standardized column naming conventions across both datasets |

---

## 🛠️ Feature Engineering

New features were engineered to enable deeper behavioral and temporal analysis:

| Feature | Description |
|---|---|
| **Profit/Loss** | Derived numeric outcome per trade based on `closed_pnl` |
| **Win Flag** | Binary indicator (1 = profitable trade, 0 = losing trade) |
| **Trade Hour** | Hour of day extracted from trade timestamp (0–23) |
| **Day of Week** | Day name extracted from trade timestamp (Mon–Sun) |
| **Trade Month** | Month extracted from trade timestamp for seasonal analysis |

These features form the backbone of the behavioral and time-series analysis performed in later stages.

---

## 📊 Exploratory Data Analysis

The EDA phase explores distributions, relationships, and anomalies across both datasets, focusing on:

- Sentiment class frequency over the observed period
- Trade volume and size distributions
- PnL distribution skewness and outliers
- Behavioral differences across Buy vs Sell sides
- Correlations between sentiment score and trading metrics

---

## 📈 Charts Generated

<div align="center">

| # | Visualization |
|---|---|
| 1 | 🎭 Market Sentiment Distribution |
| 2 | 💵 Average Closed PnL by Sentiment |
| 3 | 📉 Profit vs Loss Distribution |
| 4 | 🏆 Win Rate by Sentiment |
| 5 | 🔀 Buy vs Sell Analysis |
| 6 | 📦 Trading Volume |
| 7 | 📏 Average Trade Size |
| 8 | 🪙 Top Traded Coins |
| 9 | 💎 Top Profitable Coins |
| 10 | 👑 Top Traders |
| 11 | 📉 Worst Traders |
| 12 | 🧮 Average Profit by Coin |
| 13 | ⏰ Hourly Trading Activity |
| 14 | 📅 Trading by Day |
| 15 | 📊 PnL Distribution |
| 16 | 🔥 Correlation Heatmap |
| 17 | 📦 Closed PnL Box Plot |
| 18 | 📋 Summary Statistics |

</div>

> All charts are generated programmatically in `sentiment_analysis.ipynb` using **Matplotlib** and **Seaborn**, and exported to `reports/images/` for reuse in reporting and presentations.

---

## 📐 Statistical Analysis

The project includes a dedicated statistical summary stage covering:

- **Descriptive statistics** (mean, median, std, quartiles) for PnL, trade size, and fees across sentiment classes
- **Correlation analysis** between sentiment score and key performance metrics
- **Win rate comparison** across sentiment regimes using aggregated proportions
- **Distribution analysis** to assess skewness and the impact of outlier trades on overall profitability trends

Results from this stage directly inform the business insights and recommendations below.

---

## 💡 Business Insights

<table>
<tr><td>

**🎯 Sentiment-Driven Behavior**
Trading volume and frequency shift measurably across different sentiment regimes, suggesting sentiment acts as a behavioral trigger rather than a purely passive indicator.

**⚖️ Risk Asymmetry**
Extreme sentiment states (Extreme Fear / Extreme Greed) tend to correspond with wider PnL dispersion, indicating higher risk during emotionally charged market phases.

**🕐 Temporal Patterns**
Trading activity is not uniform across hours or days — certain time windows show consistently higher volume and different win-rate profiles.

**🪙 Asset Concentration**
A small subset of coins accounts for a disproportionate share of both volume and profitability, highlighting concentration risk in trader portfolios.

</td></tr>
</table>

---

## 🔑 Key Findings

- 📌 Trader profitability varies measurably across sentiment classifications, with certain regimes showing consistently different average closed PnL.
- 📌 Win rates are not uniform across sentiment states — some regimes are associated with meaningfully higher or lower success rates.
- 📌 Trading volume tends to spike during specific sentiment extremes, suggesting herd-driven behavior.
- 📌 A small number of top traders and top coins disproportionately drive overall profitability figures.
- 📌 Time-of-day and day-of-week patterns reveal non-random trading activity clusters.

---

## 🧭 Recommendations

1. **Adapt Position Sizing to Sentiment** — Consider reducing position size during Extreme Fear/Greed phases where PnL dispersion is highest.
2. **Monitor Herd Behavior** — Use sentiment spikes as a contextual signal rather than a standalone trading trigger.
3. **Diversify Asset Exposure** — Avoid over-concentration in a small set of coins to reduce single-asset risk.
4. **Leverage Temporal Patterns** — Align trade execution with historically favorable time windows identified in the hourly/daily analysis.
5. **Benchmark Against Top Performers** — Study behavioral patterns of top traders identified in the analysis for strategy refinement.

---

## 🚀 Future Improvements

- [ ] Incorporate additional sentiment sources (social media sentiment, on-chain metrics)
- [ ] Build a predictive ML model to forecast trader PnL from sentiment + behavioral features
- [ ] Add an interactive dashboard (Streamlit/Power BI) for live sentiment-performance monitoring
- [ ] Extend analysis to multiple exchanges beyond Hyperliquid
- [ ] Implement automated statistical hypothesis testing (t-tests, ANOVA) across sentiment groups
- [ ] Add backtesting framework to simulate sentiment-based strategies

---

## ⭐ Project Highlights

<div align="center">

| 🏆 Highlight | Description |
|---|---|
| **End-to-End Pipeline** | Complete data science lifecycle from raw CSVs to business recommendations |
| **Real-World Data** | Actual on-chain trade execution data, not simulated |
| **18+ Visualizations** | Rich, publication-ready charts covering every analytical angle |
| **Reproducible** | Fully scripted notebook with clear, sequential workflow |
| **Business-Focused** | Insights translated into actionable trading recommendations |

</div>

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat-square&logo=python&logoColor=white) |
| **Data Manipulation** | ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white) |
| **Visualization** | ![Matplotlib](https://img.shields.io/badge/-Matplotlib-11557C?style=flat-square) ![Seaborn](https://img.shields.io/badge/-Seaborn-4C72B0?style=flat-square) |
| **Environment** | ![Jupyter](https://img.shields.io/badge/-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white) |
| **Data Format** | ![CSV](https://img.shields.io/badge/-CSV-005571?style=flat-square) |
| **Version Control** | ![Git](https://img.shields.io/badge/-Git-F05032?style=flat-square&logo=git&logoColor=white) ![GitHub](https://img.shields.io/badge/-GitHub-181717?style=flat-square&logo=github&logoColor=white) |

---

## 📥 How to Clone

```bash
git clone https://github.com/<your-username>/Crypto_Sentiment_Analysis.git
cd Crypto_Sentiment_Analysis
```

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Crypto_Sentiment_Analysis.git
cd Crypto_Sentiment_Analysis

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter Notebook
jupyter notebook notebooks/sentiment_analysis.ipynb

# 5. Run all cells sequentially to reproduce the full analysis
```

---

## 📤 Output Files

| File | Description |
|---|---|
| `data/processed/final_dataset.csv` | Final merged and feature-engineered dataset |
| `reports/summary_statistics.csv` | Exported descriptive statistics |
| `reports/project_summary.csv` | High-level project metrics summary |
| `reports/Final_Report.pdf` | Complete formatted report with visuals and insights |
| `reports/images/` | All generated chart images (PNG) |

---

## 🖼️ Screenshots

### 📊 Sentiment Distribution & Performance Overview

This section showcases the core visual outputs of the analysis, generated directly within `sentiment_analysis.ipynb` and exported to `reports/images/`.

**Included visual categories:**
- Sentiment classification frequency charts
- PnL and win-rate comparisons across sentiment regimes
- Trading volume and behavioral pattern charts
- Correlation heatmap of key numeric features
- Top/worst trader and coin leaderboards

> 📁 Full-resolution chart exports are available in the `reports/images/` directory of this repository, and the complete visual report is compiled in `reports/Final_Report.pdf`.

---

## 🌟 GitHub Repository Features

- ✅ Clean, modular, well-commented Jupyter Notebook
- ✅ Fully reproducible environment via `requirements.txt`
- ✅ Structured `data/raw` vs `data/processed` separation
- ✅ Exported reports and visuals for non-technical stakeholders
- ✅ MIT Licensed for open collaboration
- ✅ `.gitignore` configured for clean version control

---

## 🤝 Contribution Guidelines

Contributions are welcome! To contribute:

1. **Fork** the repository
2. **Create** a feature branch
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Commit** your changes
   ```bash
   git commit -m "Add: your feature description"
   ```
4. **Push** to your branch
   ```bash
   git push origin feature/your-feature-name
   ```
5. **Open** a Pull Request describing your changes

Please ensure notebooks are cleared of output before committing (`Kernel > Restart & Clear Output`) to keep diffs clean.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files, to deal in the Software
without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, subject to the inclusion of the above copyright notice.
```

---

## 👤 Author Information

<div align="center">

**Santanu**
*B.Tech CSE (AI & ML) | Software Engineering Intern — FinTech*

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/)
[![LeetCode](https://img.shields.io/badge/LeetCode-Profile-FFA116?style=for-the-badge&logo=leetcode&logoColor=white)](https://leetcode.com/)

</div>

---

## 🙏 Acknowledgements

- **Hyperliquid** — for providing accessible historical trading data
- **Alternative.me** — original source methodology for the Bitcoin Fear & Greed Index
- The **open-source Python data science community** — Pandas, NumPy, Matplotlib, and Seaborn maintainers
- Everyone who reviews and provides feedback on this project

---

<div align="center">

### ⭐ If you found this project insightful, consider giving it a star!

**Made with 📊 data, 🧠 analysis, and ☕ coffee**

</div>