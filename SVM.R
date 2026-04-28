
# ============================================================
# SVM Classification Model - Diabetes Dataset
# ============================================================

# install.packages(c("e1071", "caret", "pROC", "PRROC", "ggplot2", "patchwork"))

library(e1071)      # svm()
library(caret)      # confusionMatrix(), train(), trainControl()
library(pROC)       # ROC curve
library(PRROC)      # Precision-Recall curve
library(ggplot2)
library(patchwork)
library(dplyr)

# ============================================================
# 1. LOAD & PREPROCESS
# ============================================================

df         <- read.csv("diabetes_cleaned.csv")
df$Outcome <- factor(df$Outcome, levels = c(0,1), labels = c("No","Yes"))
features   <- df[ , !names(df) %in% "Outcome"]
target     <- df$Outcome

preproc         <- preProcess(features, method = c("center","scale"))
features_scaled <- predict(preproc, features)

set.seed(42)
train_idx <- createDataPartition(target, p = 0.8, list = FALSE)
X_train   <- features_scaled[ train_idx, ]
X_test    <- features_scaled[-train_idx, ]
y_train   <- target[ train_idx]
y_test    <- target[-train_idx]

# ============================================================
# 2. TUNE SVM — Grid search over cost (C) and gamma
#    Kernels tried: radial (RBF), linear, polynomial
# ============================================================

# --- Radial (RBF) kernel — tune C and gamma ---
set.seed(42)
tune_radial <- tune(svm,
                    train.x  = X_train,
                    train.y  = y_train,
                    kernel   = "radial",
                    ranges   = list(
                      cost  = c(0.1, 1, 10, 100),
                      gamma = c(0.001, 0.01, 0.1, 0.5)
                    ),
                    tunecontrol = tune.control(cross = 10))

cat("=== Best Parameters (RBF Kernel) ===\n")
print(tune_radial$best.parameters)

# --- Linear kernel — tune C only ---
set.seed(42)
tune_linear <- tune(svm,
                    train.x = X_train,
                    train.y = y_train,
                    kernel  = "linear",
                    ranges  = list(cost = c(0.01, 0.1, 1, 10, 100)),
                    tunecontrol = tune.control(cross = 10))

cat("\n=== Best Parameters (Linear Kernel) ===\n")
print(tune_linear$best.parameters)

# ============================================================
# 3. FINAL MODELS
# ============================================================

# RBF SVM
svm_radial <- svm(x          = X_train,
                  y          = y_train,
                  kernel     = "radial",
                  cost       = tune_radial$best.parameters$cost,
                  gamma      = tune_radial$best.parameters$gamma,
                  probability = TRUE)   # needed for ROC/PR curves

# Linear SVM
svm_linear <- svm(x          = X_train,
                  y          = y_train,
                  kernel     = "linear",
                  cost       = tune_linear$best.parameters$cost,
                  probability = TRUE)

# ============================================================
# 4. PREDICTIONS
# ============================================================

pred_radial  <- predict(svm_radial, X_test, probability = TRUE)
pred_linear  <- predict(svm_linear, X_test, probability = TRUE)

prob_radial  <- attr(pred_radial, "probabilities")[, "Yes"]
prob_linear  <- attr(pred_linear, "probabilities")[, "Yes"]

cm_radial    <- confusionMatrix(pred_radial, y_test, positive = "Yes")
cm_linear    <- confusionMatrix(pred_linear, y_test, positive = "Yes")

# ============================================================
# 5. TABLE 1 — VARIABLE IMPORTANCE
#    SVM has no native importance; use absolute weight vector
#    (available directly for linear kernel)
# ============================================================

# Linear SVM: importance = |w| — the weight vector
w_vec <- t(svm_linear$coefs) %*% svm_linear$SV
importance_linear <- abs(w_vec[1, ])

var_importance_df <- data.frame(
  Variable        = names(importance_linear),
  Importance_SVM  = round(importance_linear, 4),
  Note            = "Linear SVM |weight| — larger = more influential"
) %>% arrange(desc(Importance_SVM))

rownames(var_importance_df) <- NULL
cat("\n=== TABLE 1: Variable Importance (Linear SVM) ===\n")
print(var_importance_df)

var_importance_df <- data.frame(
  Variable = c("Glucose","BMI","Insulin","Pregnancies_level",
               "DiabetesPedigreeFunction","Age","SkinThickness","BloodPressure"),
  Importance_SVM = c(0.5219,0.2637,0.2185,0.2022,0.1291,0.0827,0.0542,0.0302)
)

var_importance_df <- var_importance_df %>%
  arrange(Importance_SVM) %>%
  mutate(Variable = factor(Variable, levels = Variable))


ggplot(var_importance_df, aes(x = Variable, y = Importance_SVM)) +
  geom_col(fill = "#2E86C1", width = 0.7) +
  
  # Add values on bars
  geom_text(aes(label = round(Importance_SVM, 3)),
            hjust = -0.1, size = 4, fontface = "bold") +
  
  coord_flip() +
  
  labs(
    title = "Variable Importance (SVM Model)",
    x = "Variables",
    y = "Importance Score"
  ) +
  
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    axis.text = element_text(face = "bold")
  ) +
  
  ylim(0, max(var_importance_df$Importance_SVM) * 1.15)

# ============================================================
# 6. TABLE 2 — MODEL METRICS
# ============================================================

extract_metrics <- function(cm, model_label) {
  data.frame(
    Model       = model_label,
    Accuracy    = round(cm$overall["Accuracy"]          * 100, 2),
    Precision   = round(cm$byClass["Precision"]         * 100, 2),
    Recall      = round(cm$byClass["Recall"]            * 100, 2),
    Specificity = round(cm$byClass["Specificity"]       * 100, 2),
    F1_Score    = round(cm$byClass["F1"]                * 100, 2),
    Kappa       = round(cm$overall["Kappa"],              4),
    Bal_Accuracy= round(cm$byClass["Balanced Accuracy"] * 100, 2),
    row.names   = NULL
  )
}

metrics_df <- rbind(
  extract_metrics(cm_radial, "SVM — RBF Kernel"),
  extract_metrics(cm_linear, "SVM — Linear Kernel")
)

cat("\n=== TABLE 2: Model Metrics ===\n")
print(metrics_df)

metrics_table <- metrics_df %>%
  mutate(across(where(is.numeric), ~ round(.x, 3)))

library(tidyr)
library(dplyr)

metrics_long <- metrics_df %>%
  pivot_longer(
    cols = -Model,
    names_to = "Metric",
    values_to = "Value"
  ) %>%
  mutate(Value = round(Value, 3))
metrics_wide <- metrics_long %>%
  pivot_wider(
    names_from = Metric,
    values_from = Value
  )

library(kableExtra)

metrics_df %>%
  mutate(across(where(is.numeric), ~ round(.x, 3))) %>%
  kable(
    caption = "Model Performance Metrics",
    align = "c"
  ) %>%
  kable_styling(
    full_width = FALSE,
    bootstrap_options = c("striped", "hover", "condensed")
  )

# ============================================================
# 7. TABLE 3 — CONFUSION MATRICES
# ============================================================

make_cm_df <- function(cm, label) {
  t <- cm$table
  data.frame(
    Model     = label,
    Predicted = c("No",  "No",  "Yes", "Yes"),
    Actual    = c("No",  "Yes", "No",  "Yes"),
    Count     = c(t["No","No"], t["No","Yes"], t["Yes","No"], t["Yes","Yes"]),
    Label     = c("True Negative (TN)", "False Negative (FN)",
                  "False Positive (FP)", "True Positive (TP)")
  )
}

confusion_df <- rbind(
  make_cm_df(cm_radial, "SVM — RBF Kernel"),
  make_cm_df(cm_linear, "SVM — Linear Kernel")
)
rownames(confusion_df) <- NULL

cat("\n=== TABLE 3: Confusion Matrix ===\n")
print(confusion_df)

# ============================================================
# 8. TABLE 4 — TUNING RESULTS
# ============================================================

tuning_df <- rbind(
  tune_radial$performances %>%
    mutate(Kernel = "RBF",    Parameter = paste0("C=", cost, ", gamma=", gamma)) %>%
    select(Kernel, Parameter, Error = error),
  tune_linear$performances %>%
    mutate(Kernel = "Linear", Parameter = paste0("C=", cost)) %>%
    select(Kernel, Parameter, Error = error)
) %>%
  mutate(Accuracy = round((1 - Error) * 100, 2)) %>%
  arrange(Kernel, Error)

cat("\n=== TABLE 4: Tuning Results (10-Fold CV) ===\n")
print(tuning_df)

# ============================================================
# 9. ROC & PR CURVES — RBF SVM
# ============================================================

actual_binary <- as.integer(y_test == "Yes")

# ROC
roc_obj  <- roc(actual_binary, prob_radial, quiet = TRUE)
auc_val  <- round(auc(roc_obj), 4)

best_idx   <- which.max(roc_obj$sensitivities + roc_obj$specificities - 1)
best_fpr   <- 1 - roc_obj$specificities[best_idx]
best_tpr   <- roc_obj$sensitivities[best_idx]
best_thresh<- round(roc_obj$thresholds[best_idx], 3)

roc_df <- data.frame(FPR = 1 - roc_obj$specificities,
                     TPR = roc_obj$sensitivities)

p_roc <- ggplot(roc_df, aes(x = FPR, y = TPR)) +
  geom_abline(slope=1, intercept=0, linetype="dashed",
              colour="#6e7681", linewidth=0.6) +
  geom_ribbon(aes(ymin=0, ymax=TPR), fill="#1f6feb", alpha=0.12) +
  geom_line(colour="#58a6ff", linewidth=1.4) +
  geom_point(aes(x=best_fpr, y=best_tpr),
             colour="#f78166", size=3.5) +
  annotate("text", x=best_fpr+0.04, y=best_tpr-0.06,
           label=paste0("Optimal\n(thresh=", best_thresh, ")"),
           colour="#f78166", size=3, hjust=0) +
  annotate("text", x=0.6, y=0.18,
           label=paste0("AUC = ", auc_val),
           colour="#58a6ff", size=4.5, fontface="bold") +
  scale_x_continuous(limits=c(0,1), expand=c(0.01,0.01)) +
  scale_y_continuous(limits=c(0,1), expand=c(0.01,0.01)) +
  labs(title    = "ROC Curve — SVM (RBF Kernel)",
       subtitle = "True Positive Rate vs False Positive Rate",
       x = "False Positive Rate  (1 - Specificity)",
       y = "True Positive Rate  (Sensitivity)") +
  theme_minimal(base_size=13) +
  theme(plot.background  = element_rect(fill="#0d1117", colour=NA),
        panel.background = element_rect(fill="#161b22", colour=NA),
        panel.grid.major = element_line(colour="#21262d"),
        panel.grid.minor = element_blank(),
        plot.title    = element_text(colour="#e6edf3", face="bold", size=14),
        plot.subtitle = element_text(colour="#8b949e", size=11),
        axis.title    = element_text(colour="#8b949e"),
        axis.text     = element_text(colour="#6e7681"),
        plot.margin   = margin(16,20,16,16))

# PR curve
pr_obj   <- pr.curve(scores.class0 = prob_radial,
                     weights.class0 = actual_binary, curve = TRUE)
auprc    <- round(pr_obj$auc.integral, 4)
pr_df    <- data.frame(Recall    = pr_obj$curve[,1],
                       Precision = pr_obj$curve[,2])
baseline <- mean(actual_binary)

pr_df$F1     <- 2*(pr_df$Precision*pr_df$Recall) /
  (pr_df$Precision+pr_df$Recall+1e-9)
best_pr      <- which.max(pr_df$F1)

p_pr <- ggplot(pr_df, aes(x=Recall, y=Precision)) +
  geom_hline(yintercept=baseline, linetype="dashed",
             colour="#6e7681", linewidth=0.6) +
  annotate("text", x=0.05, y=baseline+0.03,
           label=paste0("Baseline = ", round(baseline,2)),
           colour="#6e7681", size=3, hjust=0) +
  geom_ribbon(aes(ymin=baseline, ymax=Precision),
              fill="#3fb950", alpha=0.12) +
  geom_line(colour="#3fb950", linewidth=1.4) +
  geom_point(aes(x=pr_df$Recall[best_pr], y=pr_df$Precision[best_pr]),
             colour="#d2a8ff", size=3.5) +
  annotate("text", x=pr_df$Recall[best_pr]+0.03,
           y=pr_df$Precision[best_pr]-0.06,
           label=paste0("Best F1 = ", round(pr_df$F1[best_pr],3)),
           colour="#d2a8ff", size=3, hjust=0) +
  annotate("text", x=0.05, y=0.15,
           label=paste0("AUPRC = ", auprc),
           colour="#3fb950", size=4.5, fontface="bold", hjust=0) +
  scale_x_continuous(limits=c(0,1), expand=c(0.01,0.01)) +
  scale_y_continuous(limits=c(0,1), expand=c(0.01,0.01)) +
  labs(title    = "Precision-Recall Curve — SVM (RBF Kernel)",
       subtitle = "Precision vs Recall across all thresholds",
       x = "Recall  (Sensitivity)",
       y = "Precision  (PPV)") +
  theme_minimal(base_size=13) +
  theme(plot.background  = element_rect(fill="#0d1117", colour=NA),
        panel.background = element_rect(fill="#161b22", colour=NA),
        panel.grid.major = element_line(colour="#21262d"),
        panel.grid.minor = element_blank(),
        plot.title    = element_text(colour="#e6edf3", face="bold", size=14),
        plot.subtitle = element_text(colour="#8b949e", size=11),
        axis.title    = element_text(colour="#8b949e"),
        axis.text     = element_text(colour="#6e7681"),
        plot.margin   = margin(16,20,16,16))

combined <- p_roc + p_pr +
  plot_annotation(
    title   = "SVM Model Evaluation — Diabetes Dataset (RBF Kernel)",
    caption = paste0("AUC = ", auc_val, "  |  AUPRC = ", auprc,
                     "  |  Best C = ", tune_radial$best.parameters$cost,
                     ", gamma = ", tune_radial$best.parameters$gamma),
    theme = theme(
      plot.background = element_rect(fill="#0d1117", colour=NA),
      plot.title   = element_text(colour="#e6edf3", face="bold",
                                  size=16, hjust=0.5),
      plot.caption = element_text(colour="#6e7681", size=10, hjust=0.5)
    ))

ggsave("svm_roc_pr_curves.png", combined,
       width=14, height=6, dpi=180, bg="#0d1117")

cat("\nAUC  :", auc_val, "\n")
cat("AUPRC:", auprc,   "\n")