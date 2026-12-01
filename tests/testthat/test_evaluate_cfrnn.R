test_that("evaluate_cfrnn computes correct evaluation metrics", {

  lower <- matrix(0, nrow = 3, ncol = 2)

  upper <- cbind(
    rep(2, 3),
    rep(4, 3)
  )

  actual <- rbind(
    c(0, 4),
    c(1, 5),
    c(3, 2)
  )

  intervals <- structure(
    list(
      lower = lower,
      upper = upper,
      H = 2
    ),
    class = "cfrnn_prediction"
  )

  metrics <- evaluate_cfrnn(intervals, actual)

  expect_equal(metrics$joint_coverage, 1 / 3)

  expect_equal(metrics$average_width, 3)

  expect_equal(
    metrics$marginal_coverage,
    c(2 / 3, 2 / 3)
  )

  expect_equal(
    metrics$width_by_horizon,
    c(2, 4)
  )

  expect_equal(
    metrics$joint_covered,
    c(TRUE, FALSE, FALSE)
  )

  expect_equal(metrics$n_test, 3)

})
