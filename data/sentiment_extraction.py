"""
Sentiment Analysis Pipeline for Market News
Run this script or copy sections into part1.ipynb

Usage: python sentiment_extraction.py --batch-size 10 --api-key YOUR_API_KEY
"""

import pandas as pd
import google.generativeai as genai
import json
import time
import argparse

# =============================================================================
# CONFIGURATION
# =============================================================================

BATCH_SIZE = 10  # Start with 10 for best accuracy (test 15, 20 later)
SLEEP_BETWEEN_BATCHES = 3  # seconds

# =============================================================================
# RICECO PROMPT TEMPLATE
# =============================================================================

SENTIMENT_PROMPT = """
**Role**: You are a Chartered Financial Analyst (CFA) and Quantitative Researcher with 20 years of experience analyzing market sentiment for algorithmic trading.

**Context**: You are evaluating daily market news summaries for stocks (AAPL, MSFT, TSLA) to generate sentiment scores that will drive trading signals.

**Instruction**: For each news item, analyze the financial impact and assign a sentiment score from -10 to +10.

**Scale Calibration**:
- -10: Catastrophic (fraud, bankruptcy, major lawsuit)
- -5: Significantly Negative (earnings miss, major product failure)
- 0: Neutral (no material impact on stock price)
- +5: Significantly Positive (earnings beat, successful product launch)
- +10: Exceptional (transformative acquisition, monopoly approval)

**Constraints**:
- Output ONLY valid JSON, no explanations outside JSON
- Base scores solely on information in the provided text
- Consider both explicit statements and implied sentiment

**Output Format** (JSON array):
[
  {{"date": "YYYY-MM-DD", "ticker": "SYMBOL", "sentiment_score": X.X, "reasoning": "Brief explanation"}}
]

**News Items to Analyze**:
{news_batch}
"""

# =============================================================================
# FUNCTIONS
# =============================================================================

def get_sentiment(news_batch: list, model) -> list:
    """Process a batch of news items and return sentiment scores."""
    # Format news for prompt
    formatted_news = '\n'.join([
        f"[{item['date']}] {item['asset']}: {item['summary']}"
        for item in news_batch
    ])
    
    prompt = SENTIMENT_PROMPT.format(news_batch=formatted_news)
    response = model.generate_content(prompt)
    
    # Parse JSON response
    text = response.text
    # Clean potential markdown code blocks
    if '```json' in text:
        text = text.split('```json')[1].split('```')[0]
    elif '```' in text:
        text = text.split('```')[1].split('```')[0]
    
    return json.loads(text.strip())


def process_all_news(df: pd.DataFrame, model, batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """Process all news with batching and rate limiting."""
    all_results = []
    news_list = df.to_dict('records')
    total_batches = (len(news_list) - 1) // batch_size + 1
    
    for i in range(0, len(news_list), batch_size):
        batch = news_list[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"Processing batch {batch_num}/{total_batches}...")
        
        try:
            results = get_sentiment(batch, model)
            all_results.extend(results)
            print(f"  ✓ Got {len(results)} sentiment scores")
        except Exception as e:
            print(f"  ✗ Error in batch {batch_num}: {e}")
            # Continue with next batch
        
        if i + batch_size < len(news_list):
            time.sleep(SLEEP_BETWEEN_BATCHES)
    
    return pd.DataFrame(all_results)


def validate_results(sentiment_df: pd.DataFrame, news_df: pd.DataFrame):
    """Run validation checks on the sentiment output."""
    print("\n" + "="*50)
    print("VALIDATION CHECKS")
    print("="*50)
    
    # Check 1: Row count
    expected = len(news_df)
    actual = len(sentiment_df)
    status = "✓" if actual == expected else "✗"
    print(f"{status} Row count: {actual}/{expected}")
    
    # Check 2: All tickers present
    tickers = set(sentiment_df['ticker'].unique())
    expected_tickers = {'AAPL', 'MSFT', 'TSLA'}
    status = "✓" if tickers == expected_tickers else "✗"
    print(f"{status} Tickers: {tickers}")
    
    # Check 3: Score range
    min_score = sentiment_df['sentiment_score'].min()
    max_score = sentiment_df['sentiment_score'].max()
    in_range = min_score >= -10 and max_score <= 10
    status = "✓" if in_range else "✗"
    print(f"{status} Score range: [{min_score:.1f}, {max_score:.1f}]")
    
    # Check 4: No missing values
    missing = sentiment_df['sentiment_score'].isna().sum()
    status = "✓" if missing == 0 else "✗"
    print(f"{status} Missing values: {missing}")
    
    print("="*50)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract sentiment from market news")
    parser.add_argument("--api-key", required=True, help="Google AI Studio API key")
    parser.add_argument("--batch-size", type=int, default=10, choices=[10, 15, 20],
                        help="Batch size for API calls (default: 10)")
    args = parser.parse_args()
    
    # Configure API
    genai.configure(api_key=args.api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    # Load data
    print(f"\nLoading market_news.csv...")
    market_news_df = pd.read_csv("market_news.csv")
    print(f"Loaded {len(market_news_df)} news items")
    
    # Process with specified batch size
    print(f"\nProcessing with batch_size={args.batch_size}...")
    sentiment_df = process_all_news(market_news_df, model, batch_size=args.batch_size)
    
    # Validate
    validate_results(sentiment_df, market_news_df)
    
    # Save results
    output_file = f"sentiment_data_{args.batch_size}.csv"
    sentiment_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved {len(sentiment_df)} sentiment scores to {output_file}")
