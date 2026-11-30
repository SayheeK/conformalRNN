#' Predict with a Calibrated CF-RNN Model
#'
#' Generates multi-horizon point forecasts and simultaneous conformal
#' prediction intervals for new time series using a fitted CF-RNN
#' model and horizon-specific conformal thresholds.
#'
#' @param fit An object of class \code{cfrnn_fit} returned by
#'   \code{\link{fit_cfrnn}}.
#' @param newdata A numeric matrix of dimension n by T, where n is
#'   the number of new time series and T is the number of observed
#'   time points. Each row represents one time series.
#' @param calibration An object of class \code{cfrnn_calibration}
#'   returned by \code{\link{calibrate_cfrnn}}.
#'   The calibration object must be obtained using the same
#'   fitted forecasting model.
#'
#' @return An object of class \code{cfrnn_prediction}, containing:
#'   object containing n by H matrices for
#'   point forecasts (point), lower bounds (lower), and upper bounds(upper),
#'   along with the forecasting horizon H and target miscoverage
#'   level alpha.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' set.seed(123)
#' data <- matrix(rnorm(250 * 25), nrow = 250)
#'
#' fit <- fit_cfrnn(data, H = 5, epochs = 2, seed = 123)
#' calibration <- calibrate_cfrnn(fit, alpha = 0.1)
#'
#' intervals <- predict_cfrnn(
#'   fit = fit,
#'   newdata = fit$test_x,
#'   calibration = calibration
#' )
#'
#' intervals$point
#' intervals$lower
#' intervals$upper
#' }

predict_cfrnn <- function(fit, newdata, calibration) {

  # 1. Validate the fitted object
  if (!inherits(fit, "cfrnn_fit") || !is.list(fit)) {
    stop(
      "fit must be a cfrnn_fit object returned by fit_cfrnn().",
      call. = FALSE
    )
  }

  # 2. Validate the calibration object
  if (!inherits(calibration, "cfrnn_calibration") ||
      !is.list(calibration)) {
    stop(
      paste0(
        "calibration must be a cfrnn_calibration object ",
        "returned by calibrate_cfrnn()."
      ),
      call. = FALSE
    )
  }

  H <- fit$H

  # Check consistency between fitting and calibration
  if (!isTRUE(calibration$H == H)) {
    stop(
      "The forecasting horizons of fit and calibration must match.",
      call. = FALSE
    )
  }

  q <- calibration$q

  # Validate the conformal thresholds
  if (!is.numeric(q) || !is.null(dim(q)) ||
      length(q) != H ||
      any(!is.finite(q)) || any(q < 0)) {

    stop(
      paste0(
        "Conformal thresholds must be a finite, ",
        "non-negative numeric vector of length H."
      ),
      call. = FALSE
    )
  }

  # 3. Generate point forecasts
  # Input validation is performed inside the forecasting helper.
  point <- forecast_cfrnn_matrix(fit, newdata)

  # 4. Construct horizon-specific conformal prediction intervals
  lower <- sweep(
    point,
    MARGIN = 2,
    STATS = q,
    FUN = "-"
  )

  upper <- sweep(
    point,
    MARGIN = 2,
    STATS = q,
    FUN = "+"
  )

  if (any(!is.finite(lower)) || any(!is.finite(upper))) {
    stop(
      "Non-finite prediction interval bounds were produced.",
      call. = FALSE
    )
  }

  # 5. Return prediction results
  result <- list(
    point = point,
    lower = lower,
    upper = upper,
    H = H,
    alpha = calibration$alpha
  )

  class(result) <- "cfrnn_prediction"

  return(result)
}
