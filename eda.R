# Load libraries
library(tidyverse)
library(skimr)
library(DataExplorer)
library(corrplot)
library(GGally)

df <- read.csv("diabetes.csv")

dim(df)           # rows, columns
head(df)          # first 6 rows
str(df)           # structure + data types
summary(df)       # stats for all columns
skim(df)          # rich summary (skimr)

skim_df <- skim(df) %>%
  as.data.frame()


ft <- flextable(skim_df) %>%
  autofit()

save_as_docx(ft, path = "skim_table.docx")

### Missing values
colSums(is.na(df))                        # count per column
colMeans(is.na(df)) * 100                 # % missing

# Visual
plot_missing(df)                          # DataExplorer


#duplicates
sum(duplicated(df))
df <- df[!duplicated(df), ]


# converting to factor
df$Pregnancies <- as.factor(df$Pregnancies)
df$Outcome <- as.factor(df$Outcome)


# Histogram
ggplot(df, aes(x = BloodPressure)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "white") +
  theme_minimal()

# Boxplot
ggplot(df, aes(y = Pregnancies_level)) +
  geom_boxplot(fill = "tomato") +
  theme_minimal()

# Skewness
library(e1071)
skewness(df$age, na.rm = TRUE)



## converting pregnencies into factors

df$Pregnancies_level <- case_when(
  df$Pregnancies == 0 ~ 0,
  df$Pregnancies == 1 ~ 1,
  df$Pregnancies == 2 ~ 2,
  df$Pregnancies == 3 ~ 3,
  df$Pregnancies %in% c(4, 5) ~ 4,
  df$Pregnancies %in% c(5, 6, 7) ~ 5,
  df$Pregnancies > 7 ~ 6
)

# Convert to ordered factor (recommended for ML)
df$Pregnancies_level <- factor(df$Pregnancies_level, 
                               levels = 0:6, 
                               ordered = TRUE)
table(df$Pregnancies, df$Pregnancies_level)


ggplot(df, aes(x = Pregnancies_level)) +
  geom_bar(fill = "steelblue", color = "white") +
  geom_text(stat = "count", 
            aes(label = after_stat(count)), 
            vjust = -0.5, 
            size = 3.5) +
  labs(
    x = "Pregnancy Level",
    y = "Count",
    title = "Distribution of Pregnancy Levels",
    subtitle = "0=None, 1=One, 2=Two, 3=Three, 4=Four, 5=Five-Seven, 6=Above Seven"
  ) +
  theme_minimal()

ggplot(df, aes(x = Pregnancies_level, fill = Pregnancies_level)) +
  geom_bar(color = "white") +
  geom_text(stat = "count", 
            aes(label = after_stat(count)), 
            vjust = -0.5, 
            size = 3.5) +
  scale_fill_brewer(palette = "Blues") +
  labs(
    x = "Pregnancy Level",
    y = "Count",
    title = "Distribution of Pregnancy Levels",
    subtitle = "0=None, 1=One, 2=Two, 3=Three, 4=Four, 5=Five–Seven, 6=Above Seven"
  ) +
  theme_minimal() +
  theme(legend.position = "none")


### Glucose 
# Define absurd thresholds
low_absurd  <- 60    # below this = impossible / missing
high_absurd <- 200   # above this = absurd high

# Create a category column
df$Glucose_status <- case_when(
  df$Glucose < low_absurd  ~ "Absurd Low",
  df$Glucose > high_absurd ~ "Absurd High",
  TRUE                     ~ "Valid"
)

# Check counts
table(df$Glucose_status)


library(ggplot2)

ggplot(df, aes(x = "BloodPressure")) +
  geom_histogram(binwidth = 5, color = "white") +
  scale_fill_manual(values = c(
    "Absurd Low"  = "red",
    "Absurd High" = "orange",
    "Valid"       = "steelblue"
  )) +
  geom_vline(xintercept = low_absurd,  linetype = "dashed", color = "red",    linewidth = 0.8) +
  geom_vline(xintercept = high_absurd, linetype = "dashed", color = "orange", linewidth = 0.8) +
  annotate("text", x = low_absurd  + 2, y = 75, label = "Low cutoff (60)",  color = "red",    hjust = 0, size = 3.5) +
  annotate("text", x = high_absurd - 2, y = 75, label = "High cutoff (200)", color = "orange", hjust = 1, size = 3.5) +
  labs(
    title    = "Glucose Distribution with Absurd Value Flags",
    x        = "Glucose (mg/dL)",
    y        = "Count",
    fill     = "Status"
  ) +
  theme_minimal()

# Check rows before removal
nrow(df)

# Remove absurd glucose rows
df <- df %>%
  filter(Glucose_status == "Valid")

# Check rows after removal
nrow(df)

# How many rows removed
cat("Rows removed:", nrow(df) - nrow(df))

### 9 rows removed
names(df)
df$Glucose_status <- NULL
head("BloodPressure")



### Median imputation
# Step 1: Replace 0 with NA
df$BloodPressure[df$BloodPressure == 0] <- NA

# Check how many NAs created
sum(is.na(df$BloodPressure))

# Step 2: Median imputation
df$BloodPressure[is.na(df$BloodPressure)] <- median(df$BloodPressure, na.rm = TRUE)

# Verify no NAs remain
sum(is.na(df$BloodPressure))

p2

# Extract rows where BloodPressure is less than 30
bp_outliers <- df %>%
  filter(BloodPressure < 35)

# View the full rows
View(bp_outliers)

# How many outliers
nrow(bp_outliers)

# Step 1: Replace 0 with NA
df$BloodPressure[df$BloodPressure < 40] <- NA

# Check how many NAs created
sum(is.na(df$BloodPressure))

# Step 2: Median imputation
df$BloodPressure[is.na(df$BloodPressure)] <- median(df$BloodPressure, na.rm = TRUE)

# Verify no NAs remain
sum(is.na(df$BloodPressure))


# After
p2 <- ggplot(df, aes(x = BloodPressure)) +
  geom_histogram(binwidth = 5, fill = "steelblue", color = "white") +
  labs(title = "After Mean Imputation", x = "BloodPressure", y = "Count") +
  theme_minimal()
p2

summary(df$SkinThickness)

# Distribution
ggplot(df, aes(x = SkinThickness)) +
  geom_histogram(binwidth = 2, fill = "steelblue", color = "white") +
  labs(title = "SkinThickness Distribution",
       x = "Skin Thickness (mm)", y = "Count") +
  theme_minimal()

# Count zeros (missing data)
sum(df$SkinThickness == 0)

# Count absurd highs
sum(df$SkinThickness > 63)

library(VIM)

df$SkinThickness[df$SkinThickness == 0] <- NA

df_imputed <- kNN(df, variable = "SkinThickness", k = 5)
df$SkinThickness <- df_imputed$SkinThickness
names(df)




###
summary(df$Insulin)

# Distribution
ggplot(df, aes(x = Insulin)) +
   geom_histogram(binwidth = 30, fill = "steelblue", color = "white") 
  labs(title = "Insulin Distribution",
       x = "Insulin measurement", y = "Count") +
  theme_minimal()

  ggplot(df, aes(x = BMI)) +
    geom_histogram(bins = 30, fill = "skyblue", color = "black") +
    labs(title = "BMI Distribution",
         x = "BMI",
         y = "Count") +
    theme_minimal()
  
  
# Count zeros (missing data)
sum(df$Insulin == 0)

# Count absurd highs
sum(df$Insulin > 600)

# library(VIM)

df$Insulin[df$Insulin == 0] <- NA

df_imputed <- kNN(df, variable = "Insulin", k = 5)
df$Insulin <- df_imputed$Insulin
names(df)



summary(df$DiabetesPedigreeFunction)

# Check for zeros (invalid)
sum(df$DiabetesPedigreeFunction == 0)

# Check suspiciously high values
sum(df$DiabetesPedigreeFunction > 2.5)

# View extreme rows
df %>% filter(DiabetesPedigreeFunction > 2.5) %>% print()

# Distribution plot
ggplot(df, aes(x = DiabetesPedigreeFunction)) +
  geom_histogram(binwidth = 0.08, fill = "steelblue", color = "white") +
  labs(title = "DiabetesPedigreeFunction Distribution",
       x = "Diabetes Pedigree Function", y = "Count") +
  theme_minimal()



summary(df$Age)

ggplot(df, aes(x = Age)) +
  geom_histogram(binwidth = 5, fill = "steelblue", color = "white") +
  labs(title = "Age Distribution",
       x = "Age (years)", y = "Count") +
  theme_minimal()

write.csv(df, "diabetes_cleaned.csv", row.names = FALSE)



