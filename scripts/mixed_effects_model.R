#!/usr/bin/env Rscript
# Preregistered mixed-effects logistic model for depth/distractor slopes.
# Data: primitive-valid calls under the erased schema, pooled across the
# three locked core models, from artifacts/analysis/mixed_effects_calls.csv
# (generated from artifacts/runs/full-<model>-primitive.jsonl).
suppressMessages(library(lme4))

df_all <- read.csv("artifacts/analysis/mixed_effects_calls.csv")

# Qwen sits at ceiling (100% run-level silent error at every depth/distractor
# cell under erasure; see Section 6.2), so it contributes no within-model
# variance to estimate a slope from. Including it produces classic complete-
# separation symptoms (huge SEs, degenerate Hessian). We exclude it from the
# slope model and report that explicitly, consistent with the descriptive
# finding that its slope is not estimable.
df <- df_all[df_all$model != "qwen35-9b", ]
df$model <- factor(df$model, levels = c("ministral3-14b", "olmo3-7b"))
df$depth_c <- df$depth - mean(df$depth)
df$distractor_c <- df$distractor_count - mean(df$distractor_count)

cat("N calls (Ministral + OLMo only; Qwen excluded, see comment above):", nrow(df), "\n")
cat(table(df$model), "\n\n")

fit <- glmer(
  silent_error ~ depth_c + distractor_c + model + depth_c:model + distractor_c:model + (1 | task_id),
  data = df,
  family = binomial,
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
)

print(summary(fit))

cat("\n--- Odds ratios and 95% Wald CIs ---\n")
est <- fixef(fit)
se <- sqrt(diag(vcov(fit)))
or <- exp(est)
lo <- exp(est - 1.96 * se)
hi <- exp(est + 1.96 * se)
z <- est / se
p <- 2 * pnorm(-abs(z))
out <- data.frame(term = names(est), OR = round(or, 3), CI_low = round(lo, 3),
                   CI_high = round(hi, 3), p = signif(p, 3))
print(out, row.names = FALSE)

write.csv(out, "artifacts/analysis/mixed_effects_results.csv", row.names = FALSE)
saveRDS(fit, "artifacts/analysis/mixed_effects_fit.rds")
cat("\nconvergence check:", is.null(fit@optinfo$conv$lme4$messages), "\n")
if (!is.null(fit@optinfo$conv$lme4$messages)) {
  cat("convergence messages:\n")
  print(fit@optinfo$conv$lme4$messages)
}
