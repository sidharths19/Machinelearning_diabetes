# ============================================================
# KNN Classification Model - Diabetes Dataset
# ============================================================

# Install required packages if not already installed
# install.packages(c("class", "caret", "ggplot2", "dplyr"))

library(class)      # knn()
library(caret)      # confusionMatrix(), train(), trainControl()
library(ggplot2)    # plotting
library(dplyr)      # data manipulation

# ============================================================
# 1. LOAD DATA
# ============================================================

df <- read.csv("diabetes_cleaned.csv")

cat("Dataset dimensions:", nrow(df), "rows x", ncol(df), "cols\n")
cat("Column names:", paste(names(df), collapse = ", "), "\n")
cat("\nOutcome distribution:\n")
print(table(df$Outcome))

# ============================================================
# 2. PREPROCESSING
# ============================================================

# Convert target to factor (required for classification)
df$Outcome <- factor(df$Outcome, levels = c(0, 1), labels = c("No", "Yes"))

# Separate features and target
features <- df %>% select(-Outcome)
target   <- df$Outcome

# Feature scaling (KNN is distance-based — scaling is essential)
preproc  <- preProcess(features, method = c("center", "scale"))
features_scaled <- predict(preproc, features)

# ============================================================
# 3. TRAIN / TEST SPLIT  (80 / 20)
# ============================================================

set.seed(42)
train_idx <- createDataPartition(target, p = 0.8, list = FALSE)

X_train <- features_scaled[ train_idx, ]
X_test  <- features_scaled[-train_idx, ]
y_train <- target[ train_idx]
y_test  <- target[-train_idx]

cat("\nTraining samples:", nrow(X_train), "\n")
cat("Test samples    :", nrow(X_test),  "\n")

# ============================================================
# 4. FIND OPTIMAL K  (Elbow / Accuracy plot)
# ============================================================

k_values   <- seq(1, 30, by = 2)   # odd values to avoid ties
accuracies <- numeric(length(k_values))

for (i in seq_along(k_values)) {
  preds <- knn(train = X_train,
               test  = X_test,
               cl    = y_train,
               k     = k_values[i])
  accuracies[i] <- mean(preds == y_test)
}

best_k <- k_values[which.max(accuracies)]
cat("\nBest K:", best_k,
    "| Accuracy:", round(max(accuracies) * 100, 2), "%\n")

# Plot accuracy vs K
k_df <- data.frame(K = k_values, Accuracy = accuracies)

ggplot(k_df, aes(x = K, y = Accuracy)) +
  geom_line(colour = "#2196F3", linewidth = 1) +
  geom_point(colour = "#2196F3", size = 2) +
  geom_vline(xintercept = best_k, linetype = "dashed",
             colour = "#F44336") +
  annotate("text", x = best_k + 1, y = min(accuracies) + 0.01,
           label = paste0("Best K = ", best_k), colour = "#F44336") +
  labs(title = "KNN — Accuracy vs K",
       x = "Number of Neighbours (K)",
       y = "Test Accuracy") +
  theme_minimal()

ggsave("knn_accuracy_vs_k.png", width = 7, height = 4, dpi = 150)

# ============================================================
# 5. FINAL MODEL  (using best K)
# ============================================================

final_preds <- knn(train = X_train,
                   test  = X_test,
                   cl    = y_train,
                   k     = best_k,
                   prob  = TRUE)   # prob = TRUE gives posterior probabilities

# ============================================================
# 6. EVALUATION
# ============================================================

cat("\n--- Confusion Matrix ---\n")
cm <- confusionMatrix(final_preds, y_test, positive = "Yes")
print(cm)

cat("\n--- Key Metrics ---\n")
cat("Accuracy :", round(cm$overall["Accuracy"]  * 100, 2), "%\n")
cat("Precision:", round(cm$byClass["Precision"] * 100, 2), "%\n")
cat("Recall   :", round(cm$byClass["Recall"]    * 100, 2), "%\n")
cat("F1 Score :", round(cm$byClass["F1"]        * 100, 2), "%\n")
cat("Kappa    :", round(cm$overall["Kappa"],  4), "\n")

# ============================================================
# 7. OPTIONAL — Cross-validated KNN via caret
# ============================================================

ctrl <- trainControl(method = "cv",
                     number = 10,
                     classProbs    = TRUE,
                     summaryFunction = twoClassSummary)

knn_cv <- train(x      = X_train,
                y      = y_train,
                method = "knn",
                tuneGrid   = data.frame(k = k_values),
                trControl  = ctrl,
                metric     = "ROC")

cat("\n--- 10-Fold CV Results ---\n")
print(knn_cv)
plot(knn_cv, main = "10-Fold CV: ROC vs K")




# ============================================================
# KNN Results Tables as DataFrames
# ============================================================

library(dplyr)

# ============================================================
# 1. VARIABLE IMPORTANCE TABLE
# ============================================================
# KNN is a non-parametric lazy learner — it does NOT produce
# native variable importance. As an alternative, we use the
# absolute correlation of each feature with the outcome.

importance_vals <- sapply(features_scaled, function(x)
  abs(cor(x, as.numeric(y_train == "Yes"))))

var_importance_df <- data.frame(
  Variable   = names(importance_vals),
  Importance = round(importance_vals, 4),
  Note       = "Abs. correlation with outcome (proxy — KNN has no native importance)"
) %>% arrange(desc(Importance))

rownames(var_importance_df) <- NULL
cat("=== 1. Variable Importance (Proxy) ===\n")
print(var_importance_df)


# ============================================================
# 2. MODEL METRICS — K=9 (simple method) vs K=7 (10-fold CV)
# ============================================================

# --- K=9 predictions ---
preds_k9 <- knn(train = X_train, test = X_test, cl = y_train, k = 9)
cm_k9    <- confusionMatrix(preds_k9, y_test, positive = "Yes")

# --- K=7 predictions ---
preds_k7 <- knn(train = X_train, test = X_test, cl = y_train, k = 7)
cm_k7    <- confusionMatrix(preds_k7, y_test, positive = "Yes")

metrics_df <- data.frame(
  Metric    = c("Accuracy", "Precision", "Recall (Sensitivity)",
                "Specificity", "F1 Score", "Kappa",
                "Balanced Accuracy"),
  K9_Value  = round(c(
    cm_k9$overall["Accuracy"],
    cm_k9$byClass["Precision"],
    cm_k9$byClass["Recall"],
    cm_k9$byClass["Specificity"],
    cm_k9$byClass["F1"],
    cm_k9$overall["Kappa"],
    cm_k9$byClass["Balanced Accuracy"]
  ) * c(100,100,100,100,100,1,100), 2),
  K7_Value  = round(c(
    cm_k7$overall["Accuracy"],
    cm_k7$byClass["Precision"],
    cm_k7$byClass["Recall"],
    cm_k7$byClass["Specificity"],
    cm_k7$byClass["F1"],
    cm_k7$overall["Kappa"],
    cm_k7$byClass["Balanced Accuracy"]
  ) * c(100,100,100,100,100,1,100), 2),
  Unit      = c("%","%","%","%","%","score","%"),
  Selection_Method = c(rep("Both", 7))
)

rownames(metrics_df) <- NULL
cat("\n=== 2. Model Metrics: K=9 vs K=7 ===\n")
print(metrics_df)


# ============================================================
# 3. CONFUSION MATRICES — K=9 and K=7
# ============================================================

# Extract raw 2x2 table for each
make_cm_df <- function(cm, k_label) {
  t <- cm$table
  data.frame(
    Model          = k_label,
    Predicted      = c("No",  "No",  "Yes", "Yes"),
    Actual         = c("No",  "Yes", "No",  "Yes"),
    Count          = c(t["No","No"], t["No","Yes"], t["Yes","No"], t["Yes","Yes"]),
    Label          = c("True Negative (TN)", "False Negative (FN)",
                       "False Positive (FP)", "True Positive (TP)")
  )
}

cm_k9_df <- make_cm_df(cm_k9, "K=9 (Elbow Method)")
cm_k7_df <- make_cm_df(cm_k7, "K=7 (10-Fold CV)")

confusion_df <- rbind(cm_k9_df, cm_k7_df)
rownames(confusion_df) <- NULL

cat("\n=== 3. Confusion Matrix: K=9 vs K=7 ===\n")
print(confusion_df)


# ============================================================
# 4. COMPARISON TABLE — K=9 vs K=7 with difference
# ============================================================

comparison_df <- data.frame(
  Metric             = metrics_df$Metric,
  Unit               = metrics_df$Unit,
  K9_Elbow           = metrics_df$K9_Value,
  K7_CrossVal        = metrics_df$K7_Value,
  Difference_K7_K9   = round(metrics_df$K7_Value - metrics_df$K9_Value, 2),
  Better_Model       = ifelse(
    metrics_df$Metric == "Kappa",
    ifelse(metrics_df$K7_Value > metrics_df$K9_Value, "K=7 (CV)", "K=9 (Elbow)"),
    ifelse(metrics_df$K7_Value > metrics_df$K9_Value, "K=7 (CV)", "K=9 (Elbow)")
  )
)

rownames(comparison_df) <- NULL
cat("\n=== 4. K=9 vs K=7 Comparison (Difference = K7 - K9) ===\n")
print(comparison_df)


# ============================================================
# 5. CV TUNING RESULTS TABLE (from knn_cv object)
# ============================================================

cv_results_df <- knn_cv$results %>%
  select(k, ROC, Sens, Spec) %>%
  rename(K = k, ROC_AUC = ROC, Sensitivity = Sens, Specificity = Spec) %>%
  mutate(
    ROC_AUC     = round(ROC_AUC, 4),
    Sensitivity = round(Sensitivity, 4),
    Specificity = round(Specificity, 4),
    Selected    = ifelse(K == 7, "✓ Best (CV)", ifelse(K == 9, "Elbow Pick", ""))
  )

cat("\n=== 5. 10-Fold CV Tuning Results ===\n")
print(cv_results_df)




# ============================================================
# ROC and Precision-Recall Curves — KNN (K=9)
# ============================================================

# install.packages(c("pROC", "PRROC", "ggplot2", "patchwork"))

library(class)
library(caret)
library(pROC)       # ROC curve
library(PRROC)      # Precision-Recall curve
library(ggplot2)
library(patchwork)  # combine plots side by side

# --------------------------------------------------------
# Re-run preprocessing & split (skip if already in env)
# --------------------------------------------------------
df          <- read.csv("diabetes_cleaned.csv")
df$Outcome  <- factor(df$Outcome, levels = c(0,1), labels = c("No","Yes"))
features    <- df[ , !names(df) %in% "Outcome"]
target      <- df$Outcome

preproc          <- preProcess(features, method = c("center","scale"))
features_scaled  <- predict(preproc, features)

set.seed(42)
train_idx <- createDataPartition(target, p = 0.8, list = FALSE)
X_train   <- features_scaled[ train_idx, ]
X_test    <- features_scaled[-train_idx, ]
y_train   <- target[ train_idx]
y_test    <- target[-train_idx]

# --------------------------------------------------------
# KNN K=9 with probability scores
# --------------------------------------------------------
preds_k9      <- knn(train = X_train, test = X_test,
                     cl = y_train, k = 9, prob = TRUE)

# attr(,"prob") gives probability for the WINNING class
# flip it for the "No" winning cases so we always get P(Yes)
raw_prob      <- attr(preds_k9, "prob")
prob_yes      <- ifelse(preds_k9 == "Yes", raw_prob, 1 - raw_prob)
actual_binary <- as.integer(y_test == "Yes")   # 1 = Yes, 0 = No

# --------------------------------------------------------
# 1. ROC Curve
# --------------------------------------------------------
roc_obj   <- roc(actual_binary, prob_yes, quiet = TRUE)
auc_val   <- round(auc(roc_obj), 4)

roc_df <- data.frame(
  FPR         = 1 - roc_obj$specificities,
  TPR         = roc_obj$sensitivities,
  Threshold   = roc_obj$thresholds
)

# Youden's J — optimal threshold
best_idx      <- which.max(roc_obj$sensitivities + roc_obj$specificities - 1)
best_fpr      <- 1 - roc_obj$specificities[best_idx]
best_tpr      <- roc_obj$sensitivities[best_idx]
best_thresh   <- round(roc_obj$thresholds[best_idx], 3)

p_roc <- ggplot(roc_df, aes(x = FPR, y = TPR)) +
  # Chance diagonal
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", colour = "#6e7681", linewidth = 0.6) +
  # Shaded AUC area
  geom_ribbon(aes(ymin = 0, ymax = TPR), fill = "#1f6feb", alpha = 0.12) +
  # ROC curve
  geom_line(colour = "black", linewidth = 1) +
  # Optimal point
  geom_point(aes(x = best_fpr, y = best_tpr),
             colour = "#f78166", size = 3.5, shape = 16) +
  annotate("text",
           x     = best_fpr + 0.05,
           y     = best_tpr - 0.05,
           label = paste0("Optimal\n(thresh=", best_thresh, ")"),
           colour = "#f78166", size = 3, hjust = 0) +
  # AUC label
  annotate("text",
           x = 0.62, y = 0.18,
           label = paste0("AUC = ", auc_val),
           colour = "#58a6ff", size = 4.5, fontface = "bold") +
  scale_x_continuous(limits = c(0, 1), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 1), expand = c(0.01, 0.01)) +
  labs(title    = "ROC Curve  —  KNN (K = 9)",
       x        = "False Positive Rate",
       y        = "True Positive Rate") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background  = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA),
    panel.grid.major = element_line(colour = "#21262d"),
    panel.grid.minor = element_blank(),
    plot.title       = element_text(colour = "black", face = "bold",
                                    size = 14, margin = margin(b = 4)),
    axis.title       = element_text(colour = "#8b949e"),
    axis.text        = element_text(colour = "#6e7681"),
    plot.margin      = margin(16, 20, 16, 16)
  )

# --------------------------------------------------------
# 2. Precision-Recall Curve
# --------------------------------------------------------
pr_obj  <- pr.curve(scores.class0 = prob_yes,
                    weights.class0 = actual_binary,
                    curve = TRUE)
auprc   <- round(pr_obj$auc.integral, 4)

pr_df <- data.frame(
  Recall    = pr_obj$curve[, 1],
  Precision = pr_obj$curve[, 2],
  Threshold = pr_obj$curve[, 3]
)

# Baseline = prevalence (proportion of positives)
baseline <- mean(actual_binary)

# F1-optimal point
pr_df$F1 <- 2 * (pr_df$Precision * pr_df$Recall) /
  (pr_df$Precision + pr_df$Recall + 1e-9)
best_pr_idx   <- which.max(pr_df$F1)
best_pr_rec   <- pr_df$Recall[best_pr_idx]
best_pr_prec  <- pr_df$Precision[best_pr_idx]
best_pr_f1    <- round(pr_df$F1[best_pr_idx], 3)

p_pr <- ggplot(pr_df, aes(x = Recall, y = Precision)) +
  # Baseline no-skill line
  geom_hline(yintercept = baseline,
             linetype = "dashed", colour = "#6e7681", linewidth = 0.6) +
  annotate("text", x = 0.05, y = baseline + 0.03,
           label = paste0("No-skill baseline = ", round(baseline, 2)),
           colour = "#6e7681", size = 3, hjust = 0) +
  # Shaded area
  geom_ribbon(aes(ymin = baseline, ymax = Precision),
              fill = "#3fb950", alpha = 0.12) +
  # PR curve
  geom_line(colour = "#3fb950", linewidth = 1.4) +
  # Best F1 point
  geom_point(aes(x = best_pr_rec, y = best_pr_prec),
             colour = "#d2a8ff", size = 3.5, shape = 16) +
  annotate("text",
           x     = best_pr_rec + 0.03,
           y     = best_pr_prec - 0.06,
           label = paste0("Best F1 = ", best_pr_f1),
           colour = "#d2a8ff", size = 3, hjust = 0) +
  # AUPRC label
  annotate("text",
           x = 0.05, y = 0.15,
           label = paste0("AUPRC = ", auprc),
           colour = "#3fb950", size = 4.5, fontface = "bold", hjust = 0) +
  scale_x_continuous(limits = c(0, 1), expand = c(0.01, 0.01)) +
  scale_y_continuous(limits = c(0, 1), expand = c(0.01, 0.01)) +
  labs(title    = "Precision-Recall Curve  —  KNN (K = 9)",
       subtitle = "Precision vs Recall across all thresholds",
       x        = "Recall  (Sensitivity)",
       y        = "Precision  (Positive Predictive Value)") +
  theme_minimal(base_size = 13) +
  theme(
    plot.background  = element_rect(fill = "#0d1117", colour = NA),
    panel.background = element_rect(fill = "#161b22", colour = NA),
    panel.grid.major = element_line(colour = "#21262d"),
    panel.grid.minor = element_blank(),
    plot.title       = element_text(colour = "#e6edf3", face = "bold",
                                    size = 14, margin = margin(b = 4)),
    plot.subtitle    = element_text(colour = "#8b949e", size = 11),
    axis.title       = element_text(colour = "#8b949e"),
    axis.text        = element_text(colour = "#6e7681"),
    plot.margin      = margin(16, 20, 16, 16)
  )

# --------------------------------------------------------
# 3. Combine and save
# --------------------------------------------------------
combined <- p_roc + p_pr +
  plot_annotation(
    title   = "KNN Model Evaluation — Diabetes Dataset  (K = 9)",
    caption = paste0("n_test = ", nrow(X_test),
                     "  |  Positive class: Diabetic (Yes)  |  ",
                     "AUC = ", auc_val, "  |  AUPRC = ", auprc),
    theme   = theme(
      plot.background = element_rect(fill = "#0d1117", colour = NA),
      plot.title      = element_text(colour = "#e6edf3", face = "bold",
                                     size = 16, hjust = 0.5,
                                     margin = margin(b = 8)),
      plot.caption    = element_text(colour = "#6e7681", size = 10,
                                     hjust = 0.5, margin = margin(t = 12))
    )
  )

ggsave("knn_k9_roc_pr_curves.png", combined,
       width = 14, height = 6, dpi = 180, bg = "#0d1117")

cat("Saved: knn_k9_roc_pr_curves.png\n")
cat("AUC (ROC) :", auc_val, "\n")
cat("AUPRC     :", auprc,   "\n")

cm_k9_df <- data.frame(
  Model = rep("K=9 (Elbow Method)", 4),
  Predicted = c("No", "No", "Yes", "Yes"),
  Actual = c("No", "Yes", "No", "Yes"),
  Count = c(83, 17, 15, 36),
  Label = c("TN", "FN", "FP", "TP")
)
ggplot(cm_k9_df, aes(x = Actual, y = Predicted, fill = Count)) +
  geom_tile(color = "black", size = 0.8) +
  
  # Add count + label inside tiles
  geom_text(aes(label = paste0(Label, "\n", Count)), size = 5, fontface = "bold") +
  
  scale_fill_gradient(low = "#FEE0D2", high = "#DE2D26") +
  
  labs(
    title = "Confusion Matrix (K = 9 - Elbow Method)",
    x = "Actual",
    y = "Predicted",
    fill = "Count"
  ) +
  
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    axis.text = element_text(face = "bold"),
    panel.grid = element_blank()
  )
