#!/usr/bin/env Rscript

# Recompute the post-hoc task-depth GLMM reported in the paper.
# The input CSV's `depth` column is attempted tool-node depth. The predictor
# below is the preregistered task maximum dependency depth, recovered from the
# pair identifier (d2/d4/d6) without overwriting the source column.

suppressMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("usage: Rscript recompute_task_depth_glmm.R mixed_effects_calls.csv [output.csv]")
}

input_path <- args[[1]]
output_path <- if (length(args) >= 2) args[[2]] else "task_depth_glmm_results.csv"
slopes_path <- sub("\\.csv$", "_olmo_simple_slopes.csv", output_path)

df_all <- read.csv(input_path, stringsAsFactors = FALSE)
required <- c("model", "task_id", "pair_id", "depth", "distractor_count", "silent_error")
missing <- setdiff(required, names(df_all))
if (length(missing) > 0) {
  stop(paste("missing required columns:", paste(missing, collapse = ", ")))
}

depth_match <- regexec("-d(2|4|6)-", df_all$pair_id)
depth_parts <- regmatches(df_all$pair_id, depth_match)
if (any(lengths(depth_parts) != 2)) {
  stop("could not recover task depth from every pair_id")
}

df_all$attempted_call_depth <- df_all$depth
df_all$task_depth <- as.integer(vapply(depth_parts, `[[`, character(1), 2))
if (!identical(sort(unique(df_all$task_depth)), c(2L, 4L, 6L))) {
  stop("unexpected task-depth levels")
}

distractor_match <- regexec("-x([0-4])-", df_all$pair_id)
distractor_parts <- regmatches(df_all$pair_id, distractor_match)
if (any(lengths(distractor_parts) != 2)) {
  stop("could not recover distractor_count from every pair_id")
}
distractor_from_pair <- as.integer(vapply(distractor_parts, `[[`, character(1), 2))
if (!all(distractor_from_pair == df_all$distractor_count)) {
  stop("distractor_count disagrees with pair_id encoding")
}

# Qwen's near-ceiling cells yield complete-separation symptoms, so the
# quantitative follow-up uses only the two models with estimable slopes.
df <- df_all[df_all$model != "qwen35-9b", ]
df$model <- factor(df$model, levels = c("ministral3-14b", "olmo3-7b"))
df$task_depth_c <- df$task_depth - mean(df$task_depth)
df$distractor_c <- df$distractor_count - mean(df$distractor_count)

if (nrow(df) != 848L) {
  stop(sprintf("expected 848 non-Qwen calls, found %d", nrow(df)))
}

fit <- glmer(
  silent_error ~ task_depth_c + distractor_c + model +
    task_depth_c:model + distractor_c:model + (1 | task_id),
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
)

estimate <- fixef(fit)
std_error <- sqrt(diag(vcov(fit)))
z_value <- estimate / std_error
out <- data.frame(
  term = names(estimate),
  estimate = unname(estimate),
  std_error = unname(std_error),
  odds_ratio = exp(unname(estimate)),
  ci_low = exp(unname(estimate - 1.96 * std_error)),
  ci_high = exp(unname(estimate + 1.96 * std_error)),
  z_value = unname(z_value),
  p_value = 2 * pnorm(-abs(unname(z_value)))
)

write.csv(out, output_path, row.names = FALSE)
print(out, row.names = FALSE, digits = 7)

simple_slope <- function(fit, terms) {
  beta <- fixef(fit)
  missing_terms <- setdiff(terms, names(beta))
  if (length(missing_terms) > 0) {
    stop(paste("missing fixed-effect terms:", paste(missing_terms, collapse = ", ")))
  }
  contrast <- rep(0, length(beta))
  names(contrast) <- names(beta)
  contrast[terms] <- 1
  est <- sum(contrast * beta)
  var <- as.numeric(t(contrast) %*% vcov(fit) %*% contrast)
  se <- sqrt(var)
  z <- est / se
  data.frame(
    slope = paste(terms, collapse = " + "),
    estimate = est,
    std_error = se,
    odds_ratio = exp(est),
    ci_low = exp(est - 1.96 * se),
    ci_high = exp(est + 1.96 * se),
    z_value = z,
    p_value = 2 * pnorm(-abs(z))
  )
}

olmo_slopes <- rbind(
  simple_slope(fit, c("task_depth_c", "task_depth_c:modelolmo3-7b")),
  simple_slope(fit, c("distractor_c", "distractor_c:modelolmo3-7b"))
)
rownames(olmo_slopes) <- c("olmo_task_depth", "olmo_distractor")
write.csv(olmo_slopes, slopes_path, row.names = TRUE)
cat("\n--- OLMo simple slopes ---\n")
print(olmo_slopes, row.names = TRUE, digits = 7)

cat("\nN calls:", nrow(df), "\n")
cat("singular fit:", isSingular(fit), "\n")
cat("convergence messages:",
    if (is.null(fit@optinfo$conv$lme4$messages)) "none" else fit@optinfo$conv$lme4$messages,
    "\n")
cat("wrote", output_path, "\n")
cat("wrote", slopes_path, "\n")
