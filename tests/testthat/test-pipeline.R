test_that("the complete CF-RNN workflow works correctly", {

  set.seed(123)

  l <- 250
  T <- 20
  H <- 5
  alpha <- 0.1

  # Generate independent AR(1) time series
  data <- matrix(NA_real_, nrow = l, ncol = T + H)

  for (i in seq_len(l)) {
    data[i, ] <- as.numeric(
      stats::arima.sim(
        model = list(ar = 0.7),
        n = T + H
      )
    )
  }

  # Step 1: Fit
  fit <- fit_cfrnn(
    data = data,
    H = H,
    hidden_size = 4,
    epochs = 2,
    seed = 123
  )

  # Step 2: Calibrate
  calibration <- calibrate_cfrnn(fit, alpha)

  # Step 3: Predict
  intervals <- predict_cfrnn(
    fit,
    fit$test_x,
    calibration
  )

  # Step 4: Evaluate
  metrics <- evaluate_cfrnn(
    intervals,
    fit$test_y
  )

  # Check object compatibility
  expect_s3_class(fit, "cfrnn_fit")
  expect_s3_class(calibration, "cfrnn_calibration")
  expect_s3_class(intervals, "cfrnn_prediction")

  # Check output dimensions
  expect_equal(dim(intervals$point), c(50, 5))
  expect_equal(dim(intervals$lower), c(50, 5))
  expect_equal(dim(intervals$upper), c(50, 5))

  # Check the calibration sample size
  expect_true(calibration$m >= calibration$min_m)

  # Check valid coverage
  expect_true(metrics$joint_coverage >= 0)
  expect_true(metrics$joint_coverage <= 1)

  # Check valid interval width
  expect_true(is.finite(metrics$average_width))
  expect_true(metrics$average_width >= 0)

  # Joint coverage cannot exceed marginal coverage
  expect_true(
    all(metrics$joint_coverage <= metrics$marginal_coverage)
  )

  # The full interval width should equal 2 * q
  expect_equal(
    metrics$average_width,
    2 * mean(calibration$q)
  )

})


