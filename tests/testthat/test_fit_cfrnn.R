
test_that("data are split into subsets with correct dimensions", {

  set.seed(123)

  data <- matrix(
    rnorm(250 * 25),
    nrow = 250
  )

  split <- split_cfrnn_data(
    data = data,
    H = 5,
    ref_prop = 0.8,
    train_prop = 0.75,
    seed = 123
  )

  expect_equal(dim(split$train_x), c(150, 20))
  expect_equal(dim(split$train_y), c(150, 5))

  expect_equal(dim(split$calib_x), c(50, 20))
  expect_equal(dim(split$calib_y), c(50, 5))

  expect_equal(dim(split$test_x), c(50, 20))
  expect_equal(dim(split$test_y), c(50, 5))

})

test_that("data splitting rejects insufficient series", {

  data <- matrix(
    rnorm(2 * 25),
    nrow = 2
  )

  expect_error(
    split_cfrnn_data(data, H = 5),
    "At least three independent time series"
  )

})


test_that("fit_cfrnn handles a single forecasting horizon", {

  set.seed(123)

  data <- matrix(
    rnorm(20 * 11),
    nrow = 20
  )

  fit <- NULL

  expect_no_warning(
    fit <- fit_cfrnn(
      data = data,
      H = 1,
      hidden_size = 4,
      epochs = 2,
      batch_size = 4,
      seed = 123
    )
  )

  expect_s3_class(fit, "cfrnn_fit")
  expect_equal(dim(fit$train_y), c(12, 1))
  expect_true(all(is.finite(fit$training_loss)))

})


test_that("fit_cfrnn handles a singleton final mini-batch", {

  set.seed(123)

  data <- matrix(
    rnorm(20 * 11),
    nrow = 20
  )

  fit <- NULL

  expect_no_warning(
    fit <- fit_cfrnn(
      data = data,
      H = 1,
      hidden_size = 4,
      epochs = 2,
      batch_size = 11,
      seed = 123
    )
  )

  expect_s3_class(fit, "cfrnn_fit")
  expect_equal(dim(fit$train_y), c(12, 1))
  expect_true(all(is.finite(fit$training_loss)))

})
