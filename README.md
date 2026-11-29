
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

## Remaining Work 

I plan to complete the remaining CF-RNN functions for calibration, prediction, and evaluation, finalize the Vanilla RNN implementation, 
add unit tests with code coverage, and create a vignette demonstrating the complete workflow 
using simulated time series data.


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

This is a basic example which shows you how to solve a common problem:

``` r
library(conformalRNN)
## basic example code
```

