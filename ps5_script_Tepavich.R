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
# y_val had a negative mean meaning unemployment tended to decrease over that period.
# y_train had a positive mean meaning unemployment tended to increase over that period.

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
# The first three are measured as changes in log values, HOUSTW is measured as a log level, and CUSR0000SAS is measured as a second difference of log values. 
# The negative coefficients on USTPU, NDMANEMP, IPMAT, and HOUSTW generally make economic sense because increases in employment, industrial production, and housing activity are associated with decreases in next month's change in unemployment. 
# The positive coefficient on CUSR0000SAS suggests that accelerating service-sector prices are associated with increases in unemployment, although this relationship is less straightforward. 
# UNRATE itself is not among the five predictors with the largest coefficients.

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

# The lasso model performs best on the validation data, with the lowest RMSE (0.136) and MAE (0.107). Ridge performs slightly better than the AR(1) model, while lasso improves on both. Compared with the AR(1) model, lasso reduces RMSE by approximately 10.5%. This suggests that lasso produces the most accurate forecasts of the three models, with smaller average prediction errors.

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# The Diebold-Mariano test produces a test statistic of 3.8003 and a p-value of 0.0001697. Since the p-value is below 0.05, I reject the null hypothesis of equal forecast accuracy. This indicates that the lasso model's forecasts are statistically significantly more accurate than those of the AR(1) model.

plot(
  fm_u$date[origins],
  n_kept,
  type = "l",
  xlab = "Date",
  ylab = "Number of Series Kept",
  main = "Number of Predictors Selected by Lasso Over Time"
)

# The number of series selected by lasso fluctuates considerably over time, suggesting that its predictor selection is not very stable across training samples. 
# This indicates that the number of predictors lasso retains is sensitive to the training sample, potentially reflecting changes in the relationships between economic variables over time. However, the plot only shows changes in the number of predictors selected, not whether the same predictors are consistently chosen.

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

# Housing starts appears to be a relatively sparse forecasting problem, where most of the predictive information comes from a small number of predictors, particularly the series' own recent value. Ridge performs poorly because it shrinks the coefficient on this month's housing starts value toward zero, potentially weakening an important predictor, while still retaining many less useful predictors. 
# Lasso can instead eliminate less useful predictors and retain the important ones, while AR(1) can rely directly on the previous month's housing starts value. 
# This explains why lasso and AR(1) have nearly identical RMSEs for housing starts, while ridge performs substantially worse. 
# In contrast, unemployment appears to be a denser forecasting problem, where information from many economic indicators is useful, making ridge's approach of retaining and shrinking many predictors more effective.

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

# The relationship between maximum daily temperature and peak electricity demand is nonlinear. 
# Peak electricity demand tends to be higher on particularly hot and cold days, while demand is generally lower when temperatures are moderate. 
# This creates a roughly U-shaped relationship.

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# The code above tries 12 combinations of tuning parameters.
# A depth of 2, learning rate of 0.3, and 100 rounds combination was chosen.
# Deeper trees do worse than shallow trees.

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

# boosting does the best, then quadratic, forest, linear, and srw

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# On these five days, the quadratic regression forecasts higher peak electricity demand than both the random forest and boosting models. The quadratic model predicts between 9.22 and 10.9 GW, while the forest predicts between 7.67 and 8.08 GW and boosting predicts between 8.19 and 8.68 GW. The actual demand is higher than both tree-based forecasts on every day. This happens because decision trees make predictions based on the values observed in the training data and generally cannot extrapolate beyond those values. The quadratic regression, however, can extend its estimated relationship between temperature and demand beyond the training data. This matters to a grid operator because extreme temperatures can produce demand beyond historical levels. If a forecasting model underestimates demand during these periods, the operator may not have enough electricity supply available, increasing the risk of shortages or blackouts.

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# The addition of the temperature lag feature improves the forecasting performance of both models. The updated quadratic model has an RMSE of 0.272 and an MAE of 0.191, while the updated boosting model has an RMSE of 0.300 and an MAE of 0.206. The quadratic model is now the best overall because it has lower error on both measures. These results suggest that choosing better features can be more important than simply using a more complicated model. Adding information about recent temperatures helps the models capture patterns in electricity demand more accurately. It also shows that a relatively simple model, such as quadratic regression, can outperform a more complex model like boosting when it has useful features

## Part 4

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# At \(h=3\), the unemployment logit performs best, with the lowest Brier score (0.0819) and highest AUC (0.884). At \(h=12\), the term-spread logit performs best, with a Brier score of 0.0843 and AUC of 0.815. The logit model using both predictors beats the benchmark's Brier score at both horizons. Unemployment is more useful for predicting near-term recessions because it reflects current economic conditions, while the term spread provides information about future economic expectations, making it more useful for longer-term forecasts.
# The random forest performs better than the benchmark but does not outperform the best logit models at either horizon. It may struggle because there are relatively few recession periods in the sample, giving it limited examples to learn from. Its flexibility can also lead to overfitting when data are limited. Simpler logit models may perform better because they can capture useful relationships without requiring as much data.

rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# the forecast only rises once the recession has already begun.
# this would not be helpful for a policy maker because the recession would have already started before they forecast it

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# The forecasts are not perfectly calibrated because the predicted recession probabilities do not consistently match the actual share of recessions in each group. The model overestimates recession risk in the lowest probability group (0–0.1), predicting 6.92% compared to an actual recession share of 0.392%. It also slightly overestimates risk in the 0.1–0.2 group (13.4% predicted versus 11.8% actual) and the highest probability group (0.4–1), where it predicts 60.9% compared to 41.7% actual. However, the model underestimates recession risk in the 0.2–0.4 group, predicting 27.8% when the actual recession share is 44.7%. Overall, the forecasts show some calibration issues, particularly in the lowest and highest probability groups.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# The true positive rate (TPR) is 0.491, meaning the manufacturer’s rule correctly identifies approximately 49.1% of actual recessions and would cut production plans before about half of the recessions. The false positive rate (FPR) is 0.0582, meaning the rule incorrectly signals a recession during approximately 5.82% of periods when no recession occurs, potentially causing unnecessary production cutbacks.
# If missing a recession is much more costly than a false alarm, the manufacturer should lower the 25% threshold. A lower threshold would cause the manufacturer to respond to more potential recession warnings, increasing the true positive rate and reducing the number of missed recessions, although it would also increase the false positive rate.