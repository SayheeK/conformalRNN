# Example: Multi-horizon forecasting with conformalRNN

library(conformalRNN)

# 1. Simulate independent AR(1) time series
set.seed(123)

l <- 500
T <- 50
H <- 5
alpha <- 0.1

data <- matrix(NA_real_, nrow = l, ncol = T + H)

for (i in seq_len(l)) {
  data[i, ] <- as.numeric(
    stats::arima.sim(
      model = list(ar = 0.7),
      n = T + H
    )
  )
}

# 2. Fit the RNN
fit <- fit_cfrnn(
  data = data,
  H = H,
  hidden_size = 32,
  epochs = 100,
  batch_size = 32,
  seed = 123
)

# 3. Conformal calibration
calibration <- calibrate_cfrnn(fit, alpha = alpha)

# 4. Generate prediction intervals
intervals <- predict_cfrnn(
  fit,
  fit$test_x,
  calibration
)

# 5. Evaluate prediction intervals
metrics <- evaluate_cfrnn(
  intervals,
  fit$test_y
)

# 6. Display overall results
results <- data.frame(
  Target_Coverage = 1 - alpha,
  Joint_Coverage = metrics$joint_coverage,
  Average_Width = metrics$average_width
)

print(results)

# 7. Display horizon-specific results
horizon_results <- data.frame(
  Horizon = seq_len(H),
  Threshold = calibration$q,
  Marginal_Coverage = metrics$marginal_coverage,
  Average_Width = metrics$width_by_horizon
)

print(horizon_results)
