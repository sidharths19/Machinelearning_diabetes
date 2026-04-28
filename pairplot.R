

df <- read.csv("diabetes_cleaned.csv")
names(df)
num_df <- df %>% select(where(is.numeric))
cor_matrix <- cor(num_df, use = "complete.obs")

# Heatmap
corrplot(cor_matrix, method = "color", addCoef.col = "black",
         tl.cex = 0.8, number.cex = 0.7)
#pairplot
ggpairs(df %>% select(where(is.numeric)) %>% head(5) )  # limit cols
        aes(color = factor(df$Outcome)))


table(df$Outcome)
prop.table(table(df$Outcome)) * 100

ggplot(df, aes(x = factor(Outcome))) +
  geom_bar(fill = c("steelblue", "tomato")) +
  labs(x = "Target", y = "Count") +
  theme_minimal()
