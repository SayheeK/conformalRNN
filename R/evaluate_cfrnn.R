#' Evaluate CF-RNN Prediction Intervals
#'
#' Computes empirical joint coverage and average prediction interval
#' width using prediction intervals and actual future observations.
#'
#' @param intervals An object of class \code{cfrnn_prediction}
#'   returned by \code{\link{predict_cfrnn}}.
#' @param actual A numeric matrix of dimension n by H, where n is
#'   the number of evaluated time series and H is the number of
#'   forecasting horizons. All values must be finite.
#' @return A list containing:
#'   empirical joint coverage (joint_coverage) and
#'   average interval width (average_width) as numeric scalars, horizon-level
#'   vectors for marginal coverage (marginal_coverage) and interval width
#'   (width_by_horizon) of length H, an n by H logical coverage matrix
#'   (covered), a logical vector joint_covered of length n, and the
#'   evaluated series count n_test.
#'
#' @export
#'
#' @examples
#' set.seed(1234)
#' data <- matrix(rnorm(50 * 12), nrow = 50)
#'
#' fit <- fit_cfrnn(
#'   data, H = 2, hidden_size = 4,
#'   epochs = 2, seed = 123
#' )
evaluate_cfrnn <- function(intervals, actual) {

  # 1. Validate the prediction object
  if (!inherits(intervals, "cfrnn_prediction") ||
      !is.list(intervals)) {
    stop(
      paste0(
        "intervals must be a cfrnn_prediction object ",
        "returned by predict_cfrnn()."
      ),
      call. = FALSE
    )
  }

  H <- intervals$H
  lower <- intervals$lower
  upper <- intervals$upper

  # 2. Validate the input matrices
  validate_cfrnn_matrix(actual, H, "actual")
  validate_cfrnn_matrix(lower, H, "lower")
  validate_cfrnn_matrix(upper, H, "upper")

  # Check whether all matrices have the same dimensions
  if (!identical(dim(actual), dim(lower)) ||
      !identical(dim(actual), dim(upper))) {
    stop(
      "Actual observations and interval bounds must have the same dimensions.",
      call. = FALSE
    )
  }

  # Check whether the interval bounds are valid
  if (any(lower > upper)) {
    stop(
      "Lower interval bounds must not exceed upper bounds.",
      call. = FALSE
    )
  }

  # 3. Determine whether each observation is covered
  covered <- (actual >= lower) & (actual <= upper)

  # 4. Compute empirical joint coverage
  joint_covered <- rowSums(covered) == H

  joint_coverage <- mean(joint_covered)

  # 5. Compute prediction interval widths
  widths <- upper - lower

  if (any(!is.finite(widths))) {
    stop(
      "Non-finite prediction interval widths were produced.",
      call. = FALSE
    )
  }

  average_width <- mean(widths)

  # 6. Compute horizon-specific evaluation metrics
  marginal_coverage <- colMeans(covered)

  width_by_horizon <- colMeans(widths)

  # 7. Return evaluation results
  result <- list(
    joint_coverage = joint_coverage,
    average_width = average_width,
    marginal_coverage = marginal_coverage,
    width_by_horizon = width_by_horizon,
    covered = covered,
    joint_covered = joint_covered,
    n_test = nrow(actual)
  )

  return(result)
}
