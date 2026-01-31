# Hybrid Sentiment-Momentum Trading Strategy

> **AI-Driven Quantitative Trading Strategy** leveraging LLM-based sentiment analysis and RSI momentum to capture alpha from financial news signals.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Gemini](https://img.shields.io/badge/Gemini-Pro-orange.svg)](https://ai.google.dev/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)

---

## 📊 Key Results

| Metric | Hybrid Strategy | SPY Benchmark |
|:---|:---:|:---:|
| **Total Return** | **60.24%** | ~10% |
| **Sharpe Ratio** | **4.71** | ~1.0-1.5 |
| **Alpha** | **0.85** | 0.00 |
| **Max Drawdown** | -6.07% | — |

---

## 🎯 Overview

This project implements a **hybrid trading strategy** that combines:
- **Fundamental Signals**: LLM-based sentiment analysis of financial news using Google's Gemini
- **Technical Signals**: RSI (14-day) momentum indicator

The strategy leverages prompt engineering to extract calibrated sentiment scores from market news, then blends these with technical indicators to generate robust trading signals.

---

## 📁 Project Structure

```
challenge/
├── 📓 part1.ipynb              # Sentiment extraction pipeline
├── 📓 part2.ipynb              # Signal blending & backtesting
├── 📓 part3.ipynb              # Parameter optimization (Grid Search)
├── 📓 part4.ipynb              # Final analysis & reporting
├── 📄 report.md                # Investment committee presentation
├── 📄 report.pdf               # Full report (PDF version)
├── data/
│   ├── market_news.csv         # Raw financial news data
│   ├── prices.csv              # Historical price data (AAPL, MSFT, TSLA)
│   ├── sentiment_data_10.csv   # Sentiment scores (batch size 10)
│   ├── sentiment_data_20.csv   # Sentiment scores (batch size 20) ⭐
│   └── sentiment_extraction.py # Standalone sentiment pipeline
└── graph/
    ├── benchmark.png           # Equity curve comparison
    └── heatmap.png            # Parameter optimization heatmap
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy jupyter google-generativeai matplotlib seaborn
```

### 1. Sentiment Extraction

**Option A: Jupyter Notebook**
```bash
jupyter notebook part1.ipynb
```

**Option B: Standalone Script**
```bash
cd data
python sentiment_extraction.py --api-key YOUR_GEMINI_API_KEY --batch-size 20
```

### 2. Run the Full Pipeline

```bash
jupyter notebook
# Open and run notebooks in order: part1 → part2 → part3 → part4
```

---

## 🧠 Methodology

### Sentiment Extraction (Part 1)

Uses Google's **Gemini Pro** with a carefully engineered prompt:
- **Persona**: CFA & Quantitative Researcher
- **Scale**: -10 (catastrophic) to +10 (exceptional)
- **Batch Processing**: News evaluated in batches of 20 for context calibration

### Hybrid Signal (Part 2)

```
Composite Signal = (0.70 × Sentiment) + (0.30 × RSI_normalized)
```

- **Long**: Composite Signal > +0.05
- **Short**: Composite Signal < -0.05
- **Neutral**: Otherwise

### Optimization (Part 3)

Grid search over:
- Sentiment Weight: 0.2 → 0.8
- Signal Threshold: 0.05 → 0.30

**Optimal Config**: Weight = 0.70, Threshold = 0.05

---

## 📈 Performance

### Equity Curve
![Benchmark Comparison](graph/benchmark.png)

### Parameter Sensitivity
![Optimization Heatmap](graph/heatmap.png)

---

## 🔧 Configuration

Key parameters in `data/sentiment_extraction.py`:

| Parameter | Default | Description |
|:---|:---:|:---|
| `BATCH_SIZE` | 10 | News items per API call |
| `SLEEP_BETWEEN_BATCHES` | 3s | Rate limiting delay |
| Model | `gemini-2.5-flash` | LLM for sentiment analysis |

---

## 📚 Key Files

| File | Purpose |
|:---|:---|
| `part1.ipynb` | Sentiment extraction with Gemini API |
| `part2.ipynb` | Backtesting & performance metrics |
| `part3.ipynb` | Parameter grid search optimization |
| `report.md` | Executive summary & recommendations |

---

## 🎓 Why It Works

1. **Information Advantage**: LLMs capture nuance that traditional NLP misses
2. **Leading + Lagging**: Sentiment (leading) + RSI (lagging) = direction + confirmation
3. **Context Calibration**: Batch processing reduces noise and extreme scores

---

## ⚠️ Risks & Mitigations

| Risk | Mitigation |
|:---|:---|
| Model Hallucinations | Strict prompting with fact-based justification |
| API Dependency | Local caching of sentiment scores |
| Overfitting | Broad stable zone in parameter space |

---

## 📜 License

This project is for educational and research purposes.

---

## 🤝 Contributing

Contributions welcome! Feel free to open issues or submit pull requests.

---

<p align="center">
  <b>Built with 💜 using Google Gemini & Python</b>
</p>
