library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

## Part 2

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)
mean(y_val)

# both means were close to zero meaning unemployment wasn't trending.
# y_val had a negative mean meaning unemployment tended to decrease over that period
# y_train had a positive mean meaning unemployment tended to increase over that period

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# Lasso chose a lambda of 0.01263848
# Ridge chose a lambda of 0.28683168
# When lambda is very big or very small, the RMSE increases
# Each end of the plot forecasts badly because a large lambda underfits and a small lambda overfits the data

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The lasso keeps 19 of the 121 available series. 
# The five predictors with the largest coefficients in absolute value are: 
# USTPU, NDMANEMP, IPMAT, HOUSTW, and CUSR0000SAS. 
# The first three are measured as changes in log values, HOUSTW is measured as 
# a log level, and CUSR0000SAS is measured as a second difference of log values. 
# The negative coefficients on USTPU, NDMANEMP, IPMAT, and HOUSTW generally make
# economic sense because increases in employment, industrial production, and 
# housing activity are associated with decreases in next month's change in unemployment. 
# The positive coefficient on CUSR0000SAS suggests that accelerating service-sector 
# prices are associated with increases in unemployment, although this relationship 
# is less straightforward. UNRATE itself is not among the five predictors with the 
# largest coefficients.

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# The lasso model performs best on the validation data, with the lowest 
# RMSE (0.136) and MAE (0.107). Ridge performs slightly better than the 
# AR(1) model, while lasso improves on both. Compared with the AR(1) model, 
# lasso reduces RMSE by approximately 10.5%. This suggests that lasso produces 
# the most accurate forecasts of the three models, with smaller average prediction errors.

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# The Diebold-Mariano test produces a test statistic of 3.8003 and a p-value 
# of 0.0001697. Since the p-value is below 0.05, I reject the null hypothesis
# of equal forecast accuracy. This indicates that the lasso model's forecasts
# are statistically significantly more accurate than those of the AR(1) model.

plot(
  fm_u$date[origins],
  n_kept,
  type = "l",
  xlab = "Date",
  ylab = "Number of Series Kept",
  main = "Number of Predictors Selected by Lasso Over Time"
)

# The number of series selected by lasso fluctuates considerably over time, 
# suggesting that its predictor selection is not very stable across training samples. 
# This indicates that the number of predictors lasso retains is sensitive to the training 
# sample, potentially reflecting changes in the relationships between economic variables 
# over time. However, the plot only shows changes in the number of predictors selected, 
# not whether the same predictors are consistently chosen.

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# Housing starts appears to be a relatively sparse forecasting problem, 
# where most of the predictive information comes from a small number of predictors, 
# particularly the series' own recent value. Ridge performs poorly because it shrinks 
# the coefficient on this month's housing starts value toward zero, potentially
# weakening an important predictor, while still retaining many less useful predictors. 
# Lasso can instead eliminate less useful predictors and retain the important ones, 
# while AR(1) can rely directly on the previous month's housing starts value. 
# This explains why lasso and AR(1) have nearly identical RMSEs for housing starts, 
# while ridge performs substantially worse. In contrast, unemployment appears to 
# be a denser forecasting problem, where information from many economic indicators 
# is useful, making ridge's approach of retaining and shrinking many predictors
# more effective.

## Part 3

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(x = Temp, y = Peak)) +
  geom_point(alpha = 0.4) +
  labs(
    title = "Daily Peak Electricity Demand vs. Maximum Temperature",
    x = "Maximum Daily Temperature (°C)",
    y = "Peak Electricity Demand (GW)"
  ) +
  theme_minimal()

# The relationship between maximum daily temperature and peak electricity demand 
# is nonlinear. Peak electricity demand tends to be higher on particularly hot 
# and cold days, while demand is generally lower when temperatures are moderate. 
# This creates a roughly U-shaped relationship.