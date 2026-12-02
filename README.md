
# conformalRNN

<!-- badges: start -->
<!-- badges: end -->

conformalRNN provides tools for multi-horizon time series forecasting with conformal prediction. 
The package builds on split conformal prediction, a distribution-free framework that 
constructs prediction intervals with finite-sample marginal coverage of at least (1-\alpha\) 
under exchangeability of the calibration and future observations. 
Because this guarantee depends on exchangeability rather than a specific parametric distribution, 
careful consideration of the data structure is important. 
In particular, the method is intended for settings with multiple independent time series 
where the calibration and future series can reasonably be viewed as arising from the same underlying data-generating mechanism 
and therefore exhibit comparable statistical characteristics.



## Installation

You can install the development version of conformalRNN from [GitHub](https://github.com/) with:

``` r
# install.packages("pak")
Sys.setenv(TORCH_INSTALL = "1")
pak::pak("SayheeK/conformalRNN")
```
### Additional Dependencies

conformalRNN uses the R torch package for neural network
training. If the required torch backend libraries are not
installed automatically, run:

```r
torch::install_torch()
```

Restart your R session after installation.
A GPU is not required to use this package.

The torch backend also requires compatible system libraries.
On Apple Silicon Macs, the LibTorch 2.8.0 binary may require
macOS 15 or later.

## Example

The following example demonstrates the complete
CF-RNN workflow using simulated AR(1) time series.

```r
library(conformalRNN)

# Generate simulated data
set.seed(123)

H <- 5
data <- t(replicate(250, arima.sim(model = list(ar = 0.7), n = 25)))

# Fit the RNN
fit <- fit_cfrnn(data, H = H, epochs = 10, seed = 123)

# Conformal calibration
calibration <- calibrate_cfrnn(fit, alpha = 0.1)

# Generate prediction intervals
intervals <- predict_cfrnn(fit, fit$test_x, calibration)

# Evaluate prediction performance
metrics <- evaluate_cfrnn(intervals, fit$test_y)

metrics$joint_coverage
metrics$average_width
```

For a more detailed example, see
[simulation_example.R](examples/simulation_example.R).
