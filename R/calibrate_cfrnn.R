#' Calibrate a CF-RNN Forecasting Model
#'
#' Computes absolute calibration errors and horizon-specific conformal
#' thresholds using a Bonferroni correction across forecasting horizons.
#' The fitted model is not retrained.
#' @param fit An object of class \code{cfrnn_fit} returned by
#'   \code{\link{fit_cfrnn}}.
#' @param alpha A numeric scalar strictly between 0 and 1 specifying
#'   the target joint miscoverage level. The default is 0.1.
#'   Smaller values generally yield wider prediction intervals.
#'
#' @returns An object of class cfrnn_calibration which is a list containing
#'   the conformal thresholds q (a numeric vector of length H),
#'   the m by H matrices of absolute calibration errors (scores)
#'   and calibration forecasts (calib_predictions), as well as numeric
#'   scalars for the target joint miscoverage level (alpha), the
#'   Bonferroni-adjusted miscoverage level (alpha_h), the number of
#'   calibration series (m), the number of forecasting horizons (H),
#'   the conformal order statistic index (k), and the minimum required
#'   calibration sample size (min_m).
#' @export
#'
#' @examples
#' \dontrun{
#' set.seed(1234)
#' data <- matrix(rnorm(250 * 25), nrow = 250)
#'
#' fit <- fit_cfrnn(data, H = 5, epochs = 2, seed = 123)
#' calibration <- calibrate_cfrnn(fit, alpha = 0.1)
#' calibration$q
#' }

calibrate_cfrnn <- function(fit, alpha = 0.1) {

  # 1. Validate the fitted object and alpha
  if (!inherits(fit, "cfrnn_fit") || !is.list(fit)) {
    stop(
      "fit must be a cfrnn_fit object returned by fit_cfrnn().",
      call. = FALSE
    )
  }

  if (!is.numeric(alpha) || length(alpha) != 1L ||
      !is.finite(alpha) || alpha <= 0 || alpha >= 1) {
    stop(
      "alpha must be a numeric value strictly between 0 and 1.",
      call. = FALSE
    )
  }

  # 2. Extract calibration data
  calib_x <- fit$calib_x
  calib_y <- fit$calib_y

  m <- nrow(calib_x)
  H <- fit$H

  validate_cfrnn_matrix(calib_y, H, "calib_y")

  if (nrow(calib_y) != m) {
    stop(
      "Calibration inputs and targets must have the same number of rows.",
      call. = FALSE
    )
  }

  # 3. Compute the Bonferroni-adjusted miscoverage level
  alpha_h <- alpha / H

  # Minimum calibration sample size for finite thresholds
  min_m <- ceiling(H / alpha) - 1

  # Conformal order statistic index
  # Equivalent to ceiling((m + 1) * (1 - alpha_h))
  k <- (m + 1) - floor((m + 1) * alpha_h)

  # Check sample size before model inference
  if (m < min_m || k > m) {
    stop(
      sprintf(
        paste0(
          "Insufficient calibration sample size. ",
          "At least %g series are required for H = %g ",
          "and alpha = %g, but only %g are available."
        ),
        min_m, H, alpha, m
      ),
      call. = FALSE
    )
  }

  # 4. Generate point forecasts using the fitted model
  calib_predictions <- forecast_cfrnn_matrix(fit, calib_x)

  # 5. Compute absolute calibration errors
  scores <- abs(calib_y - calib_predictions)

  if (any(!is.finite(scores))) {
    stop(
      "Non-finite calibration scores were produced.",
      call. = FALSE
    )
  }

  # 6. Compute horizon-specific conformal thresholds
  q <- compute_conformal_quantiles(scores, k)

  # 7. Return calibration results
  result <- list(
    q = q,
    scores = scores,
    calib_predictions = calib_predictions,
    alpha = alpha,
    alpha_h = alpha_h,
    m = m,
    H = H,
    k = k,
    min_m = min_m
  )

  class(result) <- "cfrnn_calibration"

  return(result)
}


# Internal helper functions


# Validate the type, dimensions, and values of a matrix.
# Shared by calibration, prediction, and evaluation.

validate_cfrnn_matrix <- function(x, columns, name) {

  if (!is.matrix(x) || !is.numeric(x) ||
      nrow(x) < 1L || ncol(x) != columns) {

    stop(
      sprintf(
        "%s must be a non-empty numeric matrix with %d columns.",
        name, columns
      ),
      call. = FALSE
    )
  }

  if (any(!is.finite(x))) {
    stop(
      sprintf("%s must contain only finite values.", name),
      call. = FALSE
    )
  }
}


# Generate point forecasts without retraining the model.
# Shared by calibration and prediction.

forecast_cfrnn_matrix <- function(fit, x) {

  validate_cfrnn_matrix(x, fit$T, "input data")

  if (!torch::torch_is_installed()) {
    stop(
      "Torch backend is unavailable. See the README installation instructions.",
      call. = FALSE
    )
  }

  # Convert n x T matrix to n x T x 1 tensor
  X_tensor <- torch::torch_tensor(
    x,
    dtype = torch::torch_float()
  )$unsqueeze(3)

  # Set the model to evaluation mode
  fit$model$eval()

  # Generate forecasts without gradient computation
  predictions <- torch::with_no_grad({
    fit$model(X_tensor)
  })

  # Convert the prediction tensor to an R matrix
  predictions <- as.array(predictions)

  # Check prediction dimensions and values
  if (!is.matrix(predictions) ||
      nrow(predictions) != nrow(x) ||
      ncol(predictions) != fit$H ||
      any(!is.finite(predictions))) {

    stop(
      "Model produced invalid forecast dimensions or non-finite values.",
      call. = FALSE
    )
  }

  return(predictions)
}


# Compute the k-th smallest calibration score for each horizon.

compute_conformal_quantiles <- function(scores, k) {

  H <- ncol(scores)

  q <- vapply(
    seq_len(H),
    function(h) {
      sort(scores[, h])[k]
    },
    numeric(1)
  )

  return(q)
}
