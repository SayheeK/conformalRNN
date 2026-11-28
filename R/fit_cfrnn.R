#' CF-RNN Forecasting Model
#'
#' Fits a Vanilla recurrent neural network for multi-horizon forecasting
#' using multiple independent time series.
#'
#' The independent time series are first divided into reference and test
#' sets. The reference set is further divided into training and calibration
#' sets. Only the training set is used to fit the RNN.
#'
#' @param data A numeric matrix where rows correspond to independent time
#'   series. The first T columns contain observed values and the final H
#'   columns contain future values.
#' @param H A positive integer specifying the number of future forecasting
#'   horizons.
#' @param ref_prop Proportion of independent series assigned to the reference
#'   set.
#' @param train_prop Proportion of the reference set assigned to training.
#' @param hidden_size Number of hidden units in the Vanilla RNN.
#' @param epochs Number of training epochs.
#' @param batch_size Mini-batch size used during training.
#' @param learning_rate Learning rate used by the Adam optimizer.
#' @param seed Optional random seed used for splitting the independent series.
#'
#' @return A list containing the fitted RNN model, training/calibration/test
#'   splits, and model settings.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' data <- matrix(rnorm(100 * 25), nrow = 100)
#'
#' fit <- fit_cfrnn(
#'   data = data,
#'   H = 5,
#'   seed = 123
#' )
#' }
fit_cfrnn <- function(data,
                      H,
                      ref_prop = 0.8,
                      train_prop = 0.75,
                      hidden_size = 32,
                      epochs = 100,
                      batch_size = 32,
                      learning_rate = 0.001,
                      seed = NULL) {


  # Hyperparameter validation


  # Validate hyperparameters before model training

  if (!is.numeric(hidden_size) ||
      length(hidden_size) != 1L ||
      !is.finite(hidden_size) ||
      hidden_size <= 0 ||
      hidden_size != floor(hidden_size)) {
    stop("hidden_size must be a positive integer.")
  }

  if (!is.numeric(epochs) ||
      length(epochs) != 1L ||
      !is.finite(epochs) ||
      epochs <= 0 ||
      epochs != floor(epochs)) {
    stop("epochs must be a positive integer.")
  }

  if (!is.numeric(batch_size) ||
      length(batch_size) != 1L ||
      !is.finite(batch_size) ||
      batch_size <= 0 ||
      batch_size != floor(batch_size)) {
    stop("batch_size must be a positive integer.")
  }

  if (!is.numeric(learning_rate) ||
      length(learning_rate) != 1L ||
      !is.finite(learning_rate) ||
      learning_rate <= 0) {
    stop("learning_rate must be a positive numeric value.")
  }

  # Split independent series into train, calibration, and test sets
  split <- split_cfrnn_data(
    data = data,
    H = H,
    ref_prop = ref_prop,
    train_prop = train_prop,
    seed = seed
  )

  train_x <- split$train_x
  train_y <- split$train_y

  # Store the number of independent series in each subset
  n_train <- nrow(split$train_x)
  m <- nrow(split$calib_x)
  n_test <- nrow(split$test_x)

  # m will be used during the conformal calibration step.

  # Check whether the required torch backend is installed
  if (!torch::torch_is_installed()) {
    stop(
      "Torch backend is not installed. Please run torch::install_torch() and restart your R session.",
      call. = FALSE
    )
  }

  # Convert training inputs to torch tensors
  X_tensor <- torch::torch_tensor(
    train_x,
    dtype = torch::torch_float()
  )

  Y_tensor <- torch::torch_tensor(
    train_y,
    dtype = torch::torch_float()
  )

  # Shape:
  # l_train x T  -->  l_train x T x 1
  X_tensor <- X_tensor$unsqueeze(3)

  # Set the torch random seed for reproducible
  # neural network weight initialization.
  #
  # set.seed() controls the R random number generator,
  # while torch_manual_seed() controls the torch RNG.

  if (!is.null(seed)) {
    torch::torch_manual_seed(seed)
  }


  # Initialize RNN model
  model <- cfrnn_model(
    hidden_size = hidden_size,
    H = H
  )

  optimizer <- torch::optim_adam(
    model$parameters,
    lr = learning_rate
  )

  n_train <- nrow(train_x)

  loss_history <- numeric(epochs)

  # Training

  for (epoch in seq_len(epochs)) {

    model$train()

    # Shuffle training series at each epoch
    indices <- sample(seq_len(n_train))

    epoch_loss <- 0
    n_batches <- 0

    batch_starts <- seq(1, n_train, by = batch_size)

    for (start in batch_starts) {

      end <- min(start + batch_size - 1, n_train)

      batch_index <- indices[start:end]

      x_batch <- X_tensor[batch_index, , ]
      y_batch <- Y_tensor[batch_index, ]

      optimizer$zero_grad()

      predictions <- model(x_batch)

      loss <- torch::nnf_mse_loss(
        predictions,
        y_batch
      )

      loss$backward()

      optimizer$step()

      epoch_loss <- epoch_loss + loss$item()
      n_batches <- n_batches + 1
    }

    loss_history[epoch] <- epoch_loss / n_batches
  }

  #model evaluation
  model$eval()

  # return objects
  result <- list(
    model = model,

    train_x = split$train_x,
    train_y = split$train_y,

    calib_x = split$calib_x,
    calib_y = split$calib_y,

    test_x = split$test_x,
    test_y = split$test_y,

    T = split$T,
    H = H,

    n_train = n_train,
    m = m,
    n_test = n_test,

    ref_prop = ref_prop,
    train_prop = train_prop,

    hidden_size = hidden_size,
    epochs = epochs,
    batch_size = batch_size,
    learning_rate = learning_rate,
    seed = seed,

    training_loss = loss_history
  )

  class(result) <- "cfrnn_fit"

  return(result)
}

# -----------------------------------------------------------------------------
# Internal helper function: Data splitting


split_cfrnn_data <- function(data,
                             H,
                             ref_prop = 0.8,
                             train_prop = 0.75,
                             seed = NULL) {


  # Input validation


  # Check the input type
  if (!is.matrix(data) || !is.numeric(data)) {
    stop("data must be a numeric matrix.")
  }

  # Check for missing and infinite values
  if (any(!is.finite(data))) {
    stop("data must contain only finite values.")
  }

  # Validate the forecasting horizon
  if (!is.numeric(H) ||
      length(H) != 1L ||
      !is.finite(H) ||
      H != floor(H) ||
      H <= 0 ||
      H >= ncol(data)) {
    stop("H must be a positive integer smaller than ncol(data).")
  }

  # Validate the splitting proportions
  if (!is.numeric(ref_prop) ||
      length(ref_prop) != 1L ||
      !is.finite(ref_prop) ||
      ref_prop <= 0 ||
      ref_prop >= 1) {
    stop("ref_prop must be between 0 and 1.")
  }

  if (!is.numeric(train_prop) ||
      length(train_prop) != 1L ||
      !is.finite(train_prop) ||
      train_prop <= 0 ||
      train_prop >= 1) {
    stop("train_prop must be between 0 and 1.")
  }

  # Determine data dimensions and subset sizes

  # l: number of independent time series
  l <- nrow(data)

  # T: number of observed time points
  T <- ncol(data) - H

  # At least three series are needed for three subsets
  if (l < 3L) {
    stop("At least three independent time series are required.")
  }

  # Calculate the number of series in each subset
  ref_size <- floor(l * ref_prop)
  train_size <- floor(ref_size * train_prop)
  calib_size <- ref_size - train_size
  test_size <- l - ref_size

  # Valid proportions do not necessarily guarantee
  # non-empty training, calibration, and test sets.
  if (any(c(train_size, calib_size, test_size) < 1L)) {
    stop(
      paste0(
        "Training, calibration, and test sets must be non-empty. ",
        "Increase the number of series or adjust the splitting proportions."
      )
    )
  }

  # The minimum calibration sample size required for finite
  # conformal intervals depends on alpha and H.
  # This condition is checked later in calibrate_cfrnn().

  # ----------------------------------------------------------
  # Random data splitting
  # ----------------------------------------------------------

  # Set the R random seed for reproducible splitting
  if (!is.null(seed)) {
    set.seed(seed)
  }

  # Split independent series into reference and test sets
  ref_index <- sample(
    seq_len(l),
    size = ref_size,
    replace = FALSE
  )

  test_index <- setdiff(seq_len(l), ref_index)

  # Preserve the original row indices when splitting
  # the reference set into training and calibration sets.
  train_index <- ref_index[
    sample.int(ref_size, size = train_size)
  ]

  calib_index <- setdiff(ref_index, train_index)

  # ----------------------------------------------------------
  # Separate observed values and future targets
  # ----------------------------------------------------------

  observed_index <- seq_len(T)
  future_index <- T + seq_len(H)

  # Use drop = FALSE to preserve matrix dimensions,
  # even when a subset contains only one series or H = 1.

  train_x <- data[
    train_index, observed_index, drop = FALSE
  ]

  train_y <- data[
    train_index, future_index, drop = FALSE
  ]

  calib_x <- data[
    calib_index, observed_index, drop = FALSE
  ]

  calib_y <- data[
    calib_index, future_index, drop = FALSE
  ]

  test_x <- data[
    test_index, observed_index, drop = FALSE
  ]

  test_y <- data[
    test_index, future_index, drop = FALSE
  ]


  return(list(
    train_x = train_x,
    train_y = train_y,

    calib_x = calib_x,
    calib_y = calib_y,

    test_x = test_x,
    test_y = test_y,

    # Retain original row indices to check for overlap
    # among training, calibration, and test sets.
    train_index = train_index,
    calib_index = calib_index,
    test_index = test_index,

    T = T,
    H = H
  ))
}


# Internal model constructor: Vanilla RNN

# Define the neural network architecture separately
# from the training procedure.
#
# hidden_size - number of hidden units in the RNN
# H           - number of forecasting horizons

cfrnn_model <- torch::nn_module(

  "cfrnn_model",

  initialize = function(hidden_size, H) {

    # Vanilla RNN layer
    self$rnn <- torch::nn_rnn(
      input_size = 1,
      hidden_size = hidden_size,
      num_layers = 1,
      nonlinearity = "tanh",
      batch_first = TRUE
    )

    # Fully connected output layer
    # Maps the final hidden state to H future predictions
    self$fc <- torch::nn_linear(
      in_features = hidden_size,
      out_features = H
    )
  },

  forward = function(x) {

    # Input dimension:
    # batch_size x T x 1

    rnn_output <- self$rnn(x)

    # Extract hidden states at all observed time points
    # Dimension: batch_size x T x hidden_size
    hidden_states <- rnn_output[[1]]

    # Extract the final hidden state along the time dimension
    # Use select() to remove only the time dimension.
    # This preserves the batch and hidden dimensions,
    # even when batch_size = 1 or hidden_size = 1.

    last_hidden <- hidden_states$select(
      dim = 2,
      index = hidden_states$size(2)
    )

    # Dimension: batch_size x hidden_size

    # Generate H future predictions simultaneously
    predictions <- self$fc(last_hidden)

    # Output dimension: batch_size x H
    return(predictions)
  }
)
