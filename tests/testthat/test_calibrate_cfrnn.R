test_that("calibrate_cfrnn returns correct conformal thresholds", {

  set.seed(123)

  data <- matrix(rnorm(250 * 25), nrow = 250)

  fit <- fit_cfrnn(
    data = data,
    H = 5,
    hidden_size = 4,
    epochs = 2,
    seed = 123
  )

  calibration <- calibrate_cfrnn(fit, alpha = 0.1)

  expect_s3_class(calibration, "cfrnn_calibration")

  expect_length(calibration$q, 5)

  expect_equal(dim(calibration$scores), c(50, 5))

  expect_equal(dim(calibration$calib_predictions), c(50, 5))

  expect_equal(calibration$alpha_h, 0.02)

  expect_equal(calibration$k, 50)

  expect_equal(
    calibration$scores,
    abs(fit$calib_y - calibration$calib_predictions)
  )

  expect_equal(
    calibration$q,
    unname(apply(calibration$scores, 2, max))
  )

})

test_that("calibrate_cfrnn enforces the minimum calibration size", {

  set.seed(123)

  data <- matrix(rnorm(245 * 25), nrow = 245)

  fit <- fit_cfrnn(
    data = data,
    H = 5,
    hidden_size = 4,
    epochs = 2,
    seed = 123
  )

  # Exactly the minimum calibration sample size
  expect_equal(nrow(fit$calib_x), 49)

  calibration <- calibrate_cfrnn(fit, alpha = 0.1)

  expect_equal(calibration$min_m, 49)
  expect_equal(calibration$k, 49)

  expect_true(all(is.finite(calibration$q)))

  # Remove one calibration series
  fit$calib_x <- fit$calib_x[-1, , drop = FALSE]
  fit$calib_y <- fit$calib_y[-1, , drop = FALSE]

  expect_error(
    calibrate_cfrnn(fit, alpha = 0.1),
    "Insufficient calibration sample size"
  )

})
