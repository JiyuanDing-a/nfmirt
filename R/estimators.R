# Constrained joint maximum-likelihood estimation.

project_to_ball <- function(theta, radius) {
  norms <- sqrt(rowSums(theta^2))
  theta * pmin(1, radius / pmax(norms, 1e-10))
}

jml_fit <- function(y, Q, maxit = 200, tol = 1e-4, C = NULL, b_bound = 4,
                            ridge = 1e-4, max_step = 1, eta_clip = 15) {
  N <- nrow(y); J <- ncol(y); K <- ncol(Q)
  if (is.null(C)) C <- sqrt(K + 1)
  theta_radius <- sqrt(C^2 - 1)
  theta <- matrix(rnorm(N * K, 0, 0.5), N, K)
  b <- rep(0, J)
  for (iter in 1:maxit) {
    b_old <- b; theta_old <- theta
    eta <- theta %*% t(Q) - matrix(b, N, J, byrow = TRUE)
    eta <- pmin(pmax(eta, -eta_clip), eta_clip)
    p <- 1 / (1 + exp(-eta))
    for (j in 1:J) {
      idx <- which(!is.na(y[, j]))
      grad <- sum(p[idx, j] - y[idx, j])
      hess <- sum(p[idx, j] * (1 - p[idx, j])) + ridge
      b[j] <- b[j] + max(min(grad / hess, max_step), -max_step)
    }
    b <- pmin(pmax(b, -b_bound), b_bound)
    eta <- theta %*% t(Q) - matrix(b, N, J, byrow = TRUE)
    eta <- pmin(pmax(eta, -eta_clip), eta_clip)
    p <- 1 / (1 + exp(-eta))
    resid <- y - p
    for (i in 1:N) {
      idx <- which(!is.na(y[i, ]))
      Qi <- Q[idx, , drop = FALSE]
      W <- p[i, idx] * (1 - p[i, idx])
      grad <- as.vector(t(Qi) %*% resid[i, idx])
      Hess <- t(Qi) %*% (Qi * W) + diag(ridge, K)
      step <- tryCatch(solve(Hess, grad), error = function(e) MASS::ginv(Hess) %*% grad)
      step <- pmax(pmin(step, max_step), -max_step)
      theta[i, ] <- theta[i, ] + step
    }
    theta <- project_to_ball(theta, theta_radius)
    shift <- colMeans(theta)
    theta <- sweep(theta, 2, shift, "-")
    b <- b - as.vector(Q %*% shift)
    theta <- project_to_ball(theta, theta_radius)
    delta <- max(max(abs(b - b_old)), max(abs(theta - theta_old)))
    if (delta < tol) break
  }
  list(b = b, theta = theta, iter = iter, converged = delta < tol)
}
