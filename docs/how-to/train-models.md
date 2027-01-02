# Train and compare models

The **Models** page trains neural networks that learn which stocks to buy and short. You choose the data, the networks and the loss functions in the browser. There is no code to write.

## Run an experiment

1. Open **Models** and choose **New experiment**.
2. **Dataset:** choose the stocks, the features, and how many trading days ahead to predict.
3. **Networks:** add one or more. The same type can be added twice with different sizes.
4. **Loss functions:** tick one or more. Every network is trained with every loss, so 3 networks and 2 losses make 6 models.
5. Choose **Train**. Models train one after another, and other backtests wait behind them.

**Change and run again** on an experiment copies its settings into a new one.

## Networks

| Network | What it does |
| --- | --- |
| Linear | A weighted sum of the features. Always include it: a network that does not beat it is not worth its complexity. |
| MLP | Scores each stock on its own and finds combinations of features. |
| GRU | Reads the last days of each stock in order. |
| Attention | Compares the stocks of a day with each other. |

## Loss functions

| Kind | Losses | The model learns |
| --- | --- | --- |
| Ranking | Correlation (IC), pairwise, squared error, Huber, direction | a score; the backtest buys high scores and shorts low ones |
| Positions | Sharpe, return minus risk, downside | the positions themselves, after trading costs |

A loss value can only be compared with the same loss. Compare models with different losses by IC, accuracy or Sharpe.

## How a model is scored

- **Only on years it has not seen.** To predict 2021, new networks train on the years before it. The latest `Validation days` of those decide when training stops. Days whose outcome overlaps the next period are left out.
- **2025 and later are not used.** They stay untouched for a final check.
- **Ignore beta and volatility** removes what those two explain from the target and from the score. Without it, ranking models mostly learn to prefer calm stocks ([why](../research/ml-cross-section-2027-01.md)).

| Metric | Meaning |
| --- | --- |
| IC | Daily rank correlation between score and later return. 0 is chance; 0.03 is already good. |
| IC t | How sure it is that the IC is not zero. |
| Accuracy | Share of stocks put on the right side of the day's middle. 50% is a coin flip. |
| Sharpe, return, drawdown | From a normal backtest of the model, with costs and fills at the next open. |

## Luck

Trying more models makes it more likely that one looks good by chance. An experiment therefore shows the IC t its best model has to exceed, given how many models it has. It does not know about your other experiments, so be stricter the more you run.

## Limits

- Lab models cannot be traded live.
- An experiment has at most 24 models. A model that trains longer than `SHUNYA_API_TRAINING_TIMEOUT_SECONDS` (default 3600) is stopped.
- Training needs about 2 GB of free memory for 100 to 200 stocks, and more for larger lists. Start with the top 100.
