# Generate study responses, Q mappings, and simulation parameters.

make_q <- function(j, k, design) {
  q <- matrix(0, j, k)
  if (design == "Ind") {
    for (dimension in seq_len(k)) q[((dimension - 1) * 10 + 1):(dimension * 10), dimension] <- 1
  } else if (k == 3 && design == "Mix") {
    q[c(1:5, 16:19, 24:30), 1] <- 1
    q[c(6:10, 16:23, 28:30), 2] <- 1
    q[c(11:15, 20:30), 3] <- 1
  } else if (k == 5 && design == "Mix") {
    q[c(1:5, 26:28, 38:42, 47:50), 1] <- 1
    q[c(6:10, 26:31, 41:50), 2] <- 1
    q[c(11:15, 29:34, 41:50), 3] <- 1
    q[c(16:20, 32:37, 43:50), 4] <- 1
    q[c(21:25, 35:40, 45, 46, 49, 50), 5] <- 1
  } else stop("Unsupported study Q-matrix design")
  q
}

q_codes <- function(q) {
  values <- vapply(seq_len(nrow(q)), function(i) paste(which(q[i, ] == 1), collapse = ","), "")
  data.frame(item_id = seq_len(nrow(q)), knowledge_code = paste("[", values, "]"))
}

training_rows <- function(y) {
  train <- matrix(NA, nrow(y) * ncol(y), 3)
  colnames(train) <- c("user_id", "item_id", "score")
  train[, 3] <- as.vector(t(y))
  row <- 1
  for (person in seq_len(nrow(y))) {
    for (item in seq_len(ncol(y))) {
      train[row, 2] <- item
      train[row, 1] <- person
      row <- row + 1
    }
  }
  train[sample(nrow(train)), ]
}

study1_draw <- function(n, cor, j, design, setting) {
  k <- j / 10
  q <- make_q(j, k, design)
  sigma <- matrix(1, k, k)
  diag(sigma) <- 1
  if (k > 1) for (a in 1:(k - 1)) for (b in (a + 1):k) sigma[a, b] <- sigma[b, a] <- cor
  theta <- sn::rmsn(n, xi = rep(0, k), sigma, rep(0, k))
  difficulty <- rnorm(j, 0, 1)
  if (setting %in% c("r_theta", "r_all")) {
    w_theta <- matrix(runif(k, 0, 5), nrow = k, ncol = 1)
    b_theta <- runif(1, -1, 1)
  } else {
    w_theta <- matrix(1, nrow = k, ncol = 1)
    b_theta <- 0
  }
  if (setting %in% c("r_P", "r_all")) {
    w_logit <- runif(1, 0, 5)
    b_logit <- runif(1, -1, 1)
  } else {
    w_logit <- 1
    b_logit <- 0
  }
  probability <- matrix(NA, n, j)
  for (item in seq_len(j)) {
    theta_q <- theta * matrix(q[item, ], nrow = n, ncol = k, byrow = TRUE)
    scalar <- theta_q %*% w_theta + b_theta
    logit <- (scalar - difficulty[item]) * w_logit + b_logit
    probability[, item] <- 1 / (1 + exp(-logit))
  }
  y <- matrix(rbinom(n * j, 1, probability), nrow = n, ncol = j)
  colnames(y) <- paste0("Item", seq_len(j))
  repeat {
    constant <- which(apply(y, 2, var) == 0)
    if (!length(constant)) break
    for (item in constant) {
      difficulty[item] <- rnorm(1, 0, 1)
      theta_q <- theta * matrix(q[item, ], nrow = n, ncol = k, byrow = TRUE)
      scalar <- theta_q %*% w_theta + b_theta
      probability[, item] <- 1 / (1 + exp(-((scalar - difficulty[item]) * w_logit + b_logit)))
      y[, item] <- rbinom(n, 1, probability[, item])
    }
  }
  parameters <- data.frame(
    param = c(rep("W_theta", k), "b_theta", "W_diff", "b_diff", "W_logit", "b_logit"),
    value = c(as.vector(w_theta), b_theta, 1, 0, w_logit, b_logit)
  )
  list("y.csv" = y, "Q.csv" = q_codes(q), "train.csv" = training_rows(y),
       "diff.csv" = difficulty, "Qmatrix.csv" = q, "theta.csv" = theta,
       "all_params.csv" = parameters)
}

study2_draw <- function(n = 1000, j = 50, k = 5, cor = 0, proportion) {
  q <- make_q(j, k, "Mix")
  sigma <- matrix(1, k, k)
  diag(sigma) <- 1
  if (k > 1) for (a in 1:(k - 1)) for (b in (a + 1):k) sigma[a, b] <- sigma[b, a] <- cor
  theta <- sn::rmsn(n, xi = rep(0, k), sigma, rep(0, k))
  augmented <- cbind(1, theta)
  d <- matrix(NA, j, 1)
  for (item in seq_len(j)) repeat {
    d[item, ] <- rnorm(1, 0, 1)
    if (abs(d[item, ]) < 3) break
  }
  d_true <- cbind(d, q)
  sigma <- matrix(c(rep(c(1, rep(cor, k)), k - 1), 1), k, k)
  b_true <- sn::rmsn(j, xi = rep(0, k), sigma, rep(0, k))
  noncomp <- matrix(1, ncol = j, nrow = n)
  for (person in seq_len(n)) for (item in seq_len(j)) for (dimension in seq_len(k)) {
    p <- if (q[item, dimension] == 1) {
      1 / (1 + exp(-q[item, dimension] * (theta[person, dimension] - b_true[item, dimension])))
    } else 1
    noncomp[person, item] <- noncomp[person, item] * p
  }
  compensatory <- 1 / (1 + exp(-(augmented %*% t(d_true))))
  comp_ratio <- c(1:(j / 2), sample((j / 2 + 1):j, proportion * (j / 2), replace = FALSE))
  # Combine compensatory and noncompensatory response blocks.
  probability <- cbind(compensatory[, comp_ratio], noncomp[, (1:j)[-comp_ratio]])
  y <- matrix(rbinom(n * j, 1, probability), nrow = n, ncol = j)
  colnames(y) <- paste0("Item", seq_len(j))
  train <- training_rows(y)
  d_comp <- d[comp_ratio]
  b_comp <- b_true[(1:j)[-comp_ratio], ]
  repeat {
    constant <- which(apply(y, 2, var) == 0)
    if (!length(constant)) break
    for (item in constant) {
      if (item %in% comp_ratio) {
        repeat {
          d[item, ] <- rnorm(1, 0, 1)
          if (abs(d[item, ]) < 3) break
        }
        d_true <- cbind(d, q)
        p_temp <- 1 / (1 + exp(-(augmented %*% t(d_true))))
        probability[, item] <- p_temp[, which(comp_ratio == item)]
      } else {
        b_true[item, ] <- sn::rmsn(1, xi = rep(0, k), sigma, rep(0, k))
        noncomp[, item] <- 1
        for (dimension in seq_len(k)) {
          p <- if (q[item, dimension] == 1) {
            1 / (1 + exp(-(theta[, dimension] - b_true[item, dimension])))
          } else 1
          noncomp[, item] <- noncomp[, item] * p
        }
        probability[, item] <- noncomp[, item]
      }
      y[, item] <- rbinom(n, 1, probability[, item])
    }
  }
  list("y.csv" = y, "Q.csv" = q_codes(q), "train.csv" = train, "d_comp.csv" = d_comp,
       "b_comp.csv" = b_comp, "Qmatrix.csv" = q, "theta.csv" = theta,
       "comp_ratio.CSV" = comp_ratio)
}
