# Machine learning on the cross-section (January 2027)

**Decision (2027-01-01): rejected.** No model is in the platform. 2025 onward was not looked at.

**Idea.** Train models on about 30 features of each large stock (returns over several periods, volatility, beta, volume, filings) to predict which stocks do best, or how much of each to hold.

**Method.** The 500 or 1,000 most traded companies at the time, delisted ones included. Each year from 2019 to 2024 is predicted by models trained only on earlier years, with a gap as long as the prediction. Ridge regression, boosted trees, a small neural network and their average. 50 best stocks, weekly, 10 bps per trade.

**Pass mark, set before the first run:** rankings predict returns with t above 2, equal weights of the same stocks are beaten with t above 2, and the return is above SPY.

| Best model of each test | t of the rankings | Return per year | Same stocks, equal weights | SPY |
|---|---|---|---|---|
| Top 500, next 21 days (average of models) | -0.2 | 11% | 16% | 17% |
| Top 500, next 5 days (trees) | 1.5 | 17% | 16% | 17% |
| Top 500, 21 days, market and industry removed (trees) | 0.9 | 10% | 16% | 17% |
| Top 1,000, 21 days, market and industry removed (trees) | 2.3 | 13% | 14% | 17% |

None passes. The top 1,000 models rank stocks slightly better than chance, but too little to pay for trading. A market-neutral long/short version lost 1 to 4% a year in every test with market and industry removed.

**Can the test find an edge at all?** A planted feature with a rank correlation of 0.03 was missed by the first version (t 0.5) and found after market and industry moves were removed from the target (ridge, t 2.4). Weaker edges than that would go unnoticed with six years of data.

**Predicting risk works, but does not help.** Trees explain 47% of the differences in next month's volatility, last month's volatility 38%. The best portfolio sized with it (lowest risk, top 200) had a Sharpe of 0.90 against 0.96 for SPY and 1.15 for the rule in [Core](core-vol-target.md).

**What could change this:** data that prices do not contain, such as analyst estimates or news, or a longer history. More models on the same data would mostly find luck.

## Why it failed (root causes, 2027-01-01)

The saved predictions for 2019 to 2024 were taken apart afterwards. 2025 onward was still not looked at. IC is the daily rank correlation between score and return.

1. **The target rewarded calm stocks.** Top 500, same target: ranking by low beta without any learning has an IC of 0.035 (t 2.7), the average of the models 0.021 (t 1.6). With beta and volatility taken out of score and return, 0.007 (t 0.6) is left.
2. **Ranks are not returns.** The worst-ranked tenth earned 1.84% per 21 days on average, the best-ranked 0.98%. The worst tenth has a beta of 1.5, and a few large winners lift its mean above its median.
3. **The long/short version was not market neutral.** Its beta was -0.20. It lost 3.1% a year; without that beta it is at +0.3%. Making the same scores beta neutral still loses 1.6%.
4. **Overfitting.** Trees have an IC of 0.190 in the years they were trained on and 0.014 in unseen years.
5. **Little data.** An IC must be about 0.036 to reach t above 2 in 80% of tries with six years. Before 2019, filing features are missing for 18 to 43% of the top 500 and 48 to 65% of the top 1,000.

Trading costs explain about 0.4% a year of the long/short loss.

**Corrected target.** The same trees, trained on the rank of the return with beta and volatility removed, in a portfolio neutral to both:

| After costs | Top 500 | Top 1,000 |
|---|---|---|
| IC in unseen years | 0.023 (t 1.7) | 0.031 (t 3.2) |
| Long/short per year, 5 bps | 1.2% (t 0.6) | 3.1% (t 2.2), Sharpe 0.92 |
| Best 50 minus equal weight per year, 10 bps | 1.3% (t 0.3) | 7.7% (t 1.5) |

This was found after studying the same years, 2020 supplies about half of the top 1,000 long/short profit, and borrowing fees are left out. It misses the pass mark above, so the decision stands, but the idea is worth a proper test.
