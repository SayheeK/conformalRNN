test_that("predict_cfrnn constructs correct prediction intervals", {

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

  intervals <- predict_cfrnn(
    fit,
    fit$test_x,
    calibration
  )

  expect_s3_class(intervals, "cfrnn_prediction")

  expect_equal(dim(intervals$point), c(50, 5))
  expect_equal(dim(intervals$lower), c(50, 5))
  expect_equal(dim(intervals$upper), c(50, 5))

  # Construct the expected threshold matrix
  q_matrix <- matrix(
    rep(calibration$q, each = 50),
    nrow = 50,
    ncol = 5
  )

  expect_equal(
    intervals$lower,
    intervals$point - q_matrix
  )

  expect_equal(
    intervals$upper,
    intervals$point + q_matrix
  )

  expect_true(all(intervals$lower <= intervals$upper))

})


test_that("predict_cfrnn handles singleton dimensions and invalid inputs", {

  set.seed(123)

  data <- matrix(rnorm(50 * 11), nrow = 50)

  fit <- fit_cfrnn(
    data = data,
    H = 1,
    hidden_size = 4,
    epochs = 2,
    seed = 123
  )

  calibration <- calibrate_cfrnn(fit, alpha = 0.1)

  # Predict a single new time series
  newdata <- fit$test_x[1, , drop = FALSE]

  intervals <- predict_cfrnn(
    fit,
    newdata,
    calibration
  )

  expect_equal(dim(intervals$point), c(1, 1))
  expect_equal(dim(intervals$lower), c(1, 1))
  expect_equal(dim(intervals$upper), c(1, 1))

  expect_true(all(is.finite(intervals$point)))

  # Invalid input: wrong number of columns
  expect_error(
    predict_cfrnn(
      fit,
      matrix(1, nrow = 1, ncol = 9),
      calibration
    ),
    "10 columns"
  )

  # Invalid input: vector instead of matrix
  expect_error(
    predict_cfrnn(
      fit,
      as.numeric(newdata),
      calibration
    ),
    "numeric matrix"
  )

})
