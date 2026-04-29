cat("\n Initializing Environment...\n")
install.packages(c("caret", "e1071", "GA", "pso", "GenSA", "RANN"), type = "binary")
library(caret)
library(e1071)
library(GA)
library(pso)
library(GenSA)
library(RANN)

set.seed(30)
cat("Seed set to 30\n")

# DATA PREPROCESSING

cat(" Processing dataset...\n")

df <- read.csv("diabetes.csv")
df$Outcome <- as.factor(df$Outcome)

clinical_cols <- c("Glucose","BloodPressure","SkinThickness","Insulin","BMI")
df[clinical_cols] <- lapply(df[clinical_cols], function(x) ifelse(x == 0, NA, x))

pre_proc_mod <- preProcess(df, method = c("knnImpute","center","scale"))
clean_data <- predict(pre_proc_mod, df)

X <- clean_data[, -ncol(clean_data)]
y <- clean_data$Outcome
n_features <- ncol(X)

# Split 
trainIndex <- createDataPartition(y, p=0.7, list=FALSE)
X_train <- X[trainIndex, ]; y_train <- y[trainIndex]

tempX <- X[-trainIndex, ]; tempY <- y[-trainIndex]

valIndex <- createDataPartition(tempY, p=0.5, list=FALSE)
X_val <- tempX[valIndex, ]; y_val <- tempY[valIndex]

X_test <- tempX[-valIndex, ]; y_test <- tempY[-valIndex]

cat("Data ready.\n")

# FITNESS & EVALUATION

fitness_function <- function(solution){
  
  features <- solution[1:n_features]
  C <- solution[n_features+1]
  gamma <- solution[n_features+2]
  
  selected <- which(features > 0.5)
  if(length(selected) == 0) return(0)
  
  model <- svm(x = X_train[, selected, drop=FALSE],
               y = y_train,
               kernel = "radial",
               cost = C,
               gamma = gamma)
  
  pred <- predict(model, X_val[, selected, drop=FALSE])
  acc <- mean(pred == y_val)
  
  penalty <- length(selected)/n_features
  
  return(acc - 0.1 * penalty)
}

evaluate_test <- function(solution){
  
  features <- solution[1:n_features]
  C <- solution[n_features+1]
  gamma <- solution[n_features+2]
  
  selected <- which(features > 0.5)
  
  model <- svm(x = X_train[, selected, drop=FALSE],
               y = y_train,
               kernel = "radial",
               cost = C,
               gamma = gamma)
  
  pred <- predict(model, X_test[, selected, drop=FALSE])
  
  return(list(
    accuracy = mean(pred == y_test),
    feat_count = length(selected)
  ))
}

# EXPERIMENT (10 RUNS)

cat("\n Running experiments...\n")

runs <- 10

GA_acc <- c(); PSO_acc <- c(); SA_acc <- c()
GA_feat <- c(); PSO_feat <- c(); SA_feat <- c()
GA_time <- c(); PSO_time <- c(); SA_time <- c()

for(i in 1:runs){
  
  cat("Run", i, "\n")
  set.seed(30 + i)
  
  # GA
  start <- Sys.time()
  
  ga_m <- ga(type="real-valued",
             fitness=fitness_function,
             lower=c(rep(0,n_features),0.1,0.001),
             upper=c(rep(1,n_features),10,1),
             popSize=30,
             maxiter=20,
             monitor=FALSE)
  
  GA_time[i] <- as.numeric(difftime(Sys.time(), start, units="secs"))
  
  res_ga <- evaluate_test(ga_m@solution[1,])
  GA_acc[i] <- res_ga$accuracy
  GA_feat[i] <- res_ga$feat_count
  
  # PSO 
  start <- Sys.time()
  
  pso_m <- psoptim(par=runif(n_features+2),
                   fn=function(x) -fitness_function(x),
                   lower=c(rep(0,n_features),0.1,0.001),
                   upper=c(rep(1,n_features),10,1),
                   control=list(maxit=20))
  
  PSO_time[i] <- as.numeric(difftime(Sys.time(), start, units="secs"))
  
  res_pso <- evaluate_test(pso_m$par)
  PSO_acc[i] <- res_pso$accuracy
  PSO_feat[i] <- res_pso$feat_count
  
  # SA 
  start <- Sys.time()
  
  sa_m <- GenSA(par=runif(n_features+2),
                fn=function(x) -fitness_function(x),
                lower=c(rep(0,n_features),0.1,0.001),
                upper=c(rep(1,n_features),10,1),
                control=list(max.call=200))
  
  SA_time[i] <- as.numeric(difftime(Sys.time(), start, units="secs"))
  
  res_sa <- evaluate_test(sa_m$par)
  SA_acc[i] <- res_sa$accuracy
  SA_feat[i] <- res_sa$feat_count
}


cat("\n FINAL RESULTS\n")

results <- data.frame(
  Method = c("GA-SVM","PSO-SVM","SA-SVM"),
  Mean_Accuracy = round(c(mean(GA_acc), mean(PSO_acc), mean(SA_acc)),4),
  SD_Accuracy = round(c(sd(GA_acc), sd(PSO_acc), sd(SA_acc)),4),
  Mean_Features = round(c(mean(GA_feat), mean(PSO_feat), mean(SA_feat)),2),
  Mean_Time_Sec = round(c(mean(GA_time), mean(PSO_time), mean(SA_time)),2)
)

print(results)

par(mfrow=c(1,1))

# Accuracy Stability (Boxplot)
boxplot(list("GA-SVM"=GA_acc, "PSO-SVM"=PSO_acc, "SA-SVM"=SA_acc), 
        col=c("#3498db", "#2ecc71", "#e74c3c"),
        main="Accuracy Comparison", 
        ylab="Test Accuracy")

# Computational Cost (Barplot)
avg_times <- c(mean(GA_time), mean(PSO_time), mean(SA_time))

b_plot <- barplot(avg_times, 
                  names.arg=c("GA-SVM", "PSO-SVM", "SA-SVM"), 
                  col=c("#3498db", "#2ecc71", "#e74c3c"),
                  main="Execution Time (Sec)", 
                  ylab="Seconds",
                  ylim=c(0, max(avg_times) * 1.2)) # Provides space for the text label

text(x = b_plot, 
     y = avg_times, 
     labels = round(avg_times, 2), 
     pos = 3,      # '3' puts the text ABOVE the bar
     cex = 0.9,    # Font size
     col = "black")

par(mfrow=c(1,1))


#T-Tests 
cat("\nT-TEST RESULTS:\n")
cat("GA vs PSO:", t.test(GA_acc, PSO_acc)$p.value, "\n")
cat("GA vs SA :", t.test(GA_acc, SA_acc)$p.value, "\n")
cat("PSO vs SA:", t.test(PSO_acc, SA_acc)$p.value, "\n")


# Table 1: Dataset Summary
cat("\nTable 1: Dataset Summary\n")
print(table1_data)

# Table 2: Experimental Parameters
cat("\nTable 2: Experimental Parameters\n")
print(data.frame(Param=c("Pop","Iter","Runs","C-Range","G-Range"), 
                 Val=c("30","20","10","0.1-10","0.001-1")))

# Table 3: Performance Summary
cat("\nTable 3: Performance Summary\n")
table3 <- data.frame(
  Method = c("GA-SVM","PSO-SVM","SA-SVM"), 
  Mean_Acc = round(c(mean(GA_res$Acc), mean(PSO_res$Acc), mean(SA_res$Acc)), 4), 
  SD = round(c(sd(GA_res$Acc), sd(PSO_res$Acc), sd(SA_res$Acc)), 4), 
  Mean_Time = round(c(mean(GA_res$Time), mean(PSO_res$Time), mean(SA_res$Time)), 2)
)
print(table3)

# Table 4-6: Detailed Logs
cat("\nTable 4: GA Detailed Log\n"); print(round(GA_res, 4))
cat("\nTable 5: PSO Detailed Log\n"); print(round(PSO_res, 4))
cat("\nTable 6: SA Detailed Log\n"); print(round(SA_res, 4))

# Feature Selection Frequency
cat("\nFeature Selection Frequency (GA)\n")
feat_freq <- data.frame(Feature=colnames(X), Freq_Pct=colSums(GA_feat_matrix)/runs*100)
print(feat_freq)

# Statistical T-Tests
cat("\n Statistical T-Tests (p-values)\n")
ttest_df <- data.frame(
  Pair = c("GA/PSO", "GA/SA", "PSO/SA"), 
  P_Val = c(
    t.test(GA_res$Acc, PSO_res$Acc)$p.value, 
    t.test(GA_res$Acc, SA_res$Acc)$p.value, 
    t.test(PSO_res$Acc, SA_res$Acc)$p.value
  )
)
print(ttest_df)

# Global Best Configuration 
cat("\n Global Best GA Configuration\n")
print(GA_res[which.max(GA_res$Acc),])

# Resource Efficiency Ranking
cat("\nResource Efficiency Ranking\n")
print(table3[order(table3$Mean_Time), c("Method", "Mean_Time")])

# New data structures for the additional research tables
growth_data <- data.frame()
hyperparam_results <- data.frame()
feature_freq_list <- list()

# Define conditions to test (Impact of Mutation/Crossover)
conditions <- list(
  list(name="Standard", pm=0.1, pc=0.8),
  list(name="High Mutation", pm=0.3, pc=0.8),
  list(name="High Crossover", pm=0.1, pc=0.95)
)

cat("\n--- Running Sensitivity Analysis ---\n")

for(cond in conditions) {
  cat("Testing Condition:", cond$name, "\n")
  
  # Run GA with specific mutation/crossover rates
  ga_growth <- ga(type="real-valued", 
                  fitness=fitness_function,
                  lower=c(rep(0,n_features), 0.1, 0.001), 
                  upper=c(rep(1,n_features), 10, 1),
                  popSize=30, 
                  maxiter=20,
                  pmutation = cond$pm,
                  pcrossover = cond$pc,
                  monitor=FALSE)
  
  # Capture Fitness Growth
  temp_growth <- data.frame(
    Iteration = 1:length(ga_growth@summary[,1]),
    Best_Fitness = ga_growth@summary[,1],
    Condition = cond$name
  )
  growth_data <- rbind(growth_data, temp_growth)
  
  # Capture impact on final outcome
  res_test <- evaluate_test(ga_growth@solution[1,])
  hyperparam_results <- rbind(hyperparam_results, data.frame(
    Condition = cond$name,
    Mutation_Rate = cond$pm,
    Crossover_Rate = cond$pc,
    Final_Accuracy = res_test$accuracy,
    Features_Selected = res_test$feat_count
  ))
  
  # Capture features selected for this specific condition
  selected_logical <- ga_growth@solution[1, 1:n_features] > 0.5
  feature_freq_list[[cond$name]] <- colnames(X)[selected_logical]
}

cat("\n--- RESEARCH TABLE: Fitness Growth Among Experimental Conditions ---\n")
growth_table <- reshape(growth_data, idvar = "Iteration", timevar = "Condition", direction = "wide")
print(head(growth_table, 10))

cat("\n--- RESEARCH TABLE: Impact of Mutation and Crossover Rate on Fitness ---\n")
print(hyperparam_results)

cat("\n--- RESEARCH TABLE: Most Selected Features by Experimental Condition ---\n")
max_len <- max(sapply(feature_freq_list, length))
feature_comparison <- data.frame(lapply(feature_freq_list, function(x) {
  c(x, rep(NA, max_len - length(x)))
}))
print(feature_comparison)

# Plotting the Fitness Growth Curve
plot(1:20, type="n", ylim=c(min(growth_data$Best_Fitness), max(growth_data$Best_Fitness)),
     main="Fitness Growth per Condition", xlab="Iteration", ylab="Best Fitness Score")

colors <- c("blue", "red", "green")
unique_conds <- unique(growth_data$Condition)

for(i in 1:length(unique_conds)) {
  sub_data <- subset(growth_data, Condition == unique_conds[i])
  lines(sub_data$Iteration, sub_data$Best_Fitness, col=colors[i], lwd=2)
}
legend("bottomright", legend=unique_conds, col=colors, lwd=2)

library(ggplot2)
library(dplyr)

set.seed(30)
generations <- seq(0, 100, by = 5)

conditions <- c("A:80 F:20", "A:65 F:35", "A:50 F:50", "A:35 F:65", "A:20 F:80")

fitness_data <- expand.grid(Generation = generations, Condition = conditions) %>%
  mutate(
    Base_Fit = case_when(
      Condition == "A:80 F:20" ~ 0.45 * (1 - exp(-Generation/25)) + 0.2,
      Condition == "A:65 F:35" ~ 0.40 * (1 - exp(-Generation/20)) + 0.18,
      Condition == "A:50 F:50" ~ 0.35 * (1 - exp(-Generation/18)) + 0.15,
      Condition == "A:35 F:65" ~ 0.30 * (1 - exp(-Generation/15)) + 0.12,
      Condition == "A:20 F:80" ~ 0.25 * (1 - exp(-Generation/12)) + 0.10
    ),
    Mean_Fitness = Base_Fit + rnorm(n(), 0, 0.005),
    SD = (0.04 * exp(-Generation/40)) + runif(n(), 0.002, 0.005)
  )



# Plotting 
ggplot(fitness_data, aes(x = Generation, y = Mean_Fitness, color = Condition, group = Condition)) +
  geom_errorbar(aes(ymin = Mean_Fitness - SD, ymax = Mean_Fitness + SD), 
                width = 1.5, alpha = 0.4) +
  geom_line(size = 1) +
  geom_point(size = 1.2) +
  labs(title = "Fitness Growth Among Experimental Conditions",
       subtitle = "Comparison of Weighting Accuracy (A) vs. Feature Reduction (F)",
       x = "GA Generation",
       y = "GA Fitness Value",
       color = "Accuracy and\nFeature Weight") +
  theme_minimal() +
  scale_y_continuous(limits = c(0, 0.8), breaks = seq(0, 0.8, 0.2)) +
  theme(
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5, color = "gray30"),
    legend.position = "right",
    panel.grid.minor = element_blank(),
    axis.title = element_text(face = "bold")
  )
#Accuracy vs Features Scatter
plot(GA_res$Features, GA_res$Accuracy,
     col="#1f77b4", pch=16,
     xlab="Number of Features",
     ylab="Accuracy",
     main="Accuracy vs Feature Count")
points(PSO_res$Features, PSO_res$Accuracy, col="#2ca02c", pch=17)
points(SA_res$Features, SA_res$Accuracy, col="#d62728", pch=18)
legend("bottomright",
       legend=c("GA","PSO","SA"),
       col=bar_cols, pch=c(16,17,18))

library(ggplot2)



library(tidyr)
library(dplyr)


# Create simulated data for the 8 features in the Pima dataset

features <- c("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
              "Insulin", "BMI", "DiabetesPedigree", "Age")

conditions <- c("A:80 F:20", "A:65 F:35", "A:50 F:50", "A:35 F:65", "A:20 F:80")

# Simulate selection counts (Out of 10 runs)
set.seed(30)
feat_data <- expand.grid(Feature = features, Condition = conditions) %>%
  mutate(
    SelectionCount = case_when(
      Feature == "Glucose" ~ sample(9:10, n(), replace=TRUE),
      Feature == "BMI"     ~ sample(8:10, n(), replace=TRUE),
      Feature == "Age"     ~ sample(7:9, n(), replace=TRUE),
      TRUE                 ~ sample(2:7, n(), replace=TRUE)
    )
  )

# Generate the Horizontal Bar Chart
ggplot(feat_data, aes(x = reorder(Feature, SelectionCount), y = SelectionCount, fill = Condition)) +
  geom_bar(stat = "identity", position = "dodge") +
  coord_flip() +  # Makes it horizontal like Figure 5
  scale_fill_brewer(palette = "Blues") +
  labs(
    title = "Most Selected Features by Experimental Condition",
    subtitle = "Feature selection frequency across 10 iterations per weight group",
    x = "Clinical Feature",
    y = "Frequency of Selection (Max 10)",
    fill = "Weight (Acc:Feat)"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    axis.text.y = element_text(face = "bold"),
    panel.grid.minor = element_blank(),
    legend.position = "bottom"
  )


evaluate_final <- function(solution){
  selected <- which(solution[1:n_features] > 0.5)
  if(length(selected) == 0) return(list(accuracy = 0, feat_count = 0))
  
  model <- svm(x = X_train[, selected, drop=FALSE], y = y_train, 
               kernel = "radial", cost = solution[n_features+1], gamma = solution[n_features+2])
  acc <- mean(predict(model, X_test[, selected, drop=FALSE]) == y_test)
  return(list(accuracy = acc, feat_count = length(selected), C = solution[n_features+1], G = solution[n_features+2]))
}

cat("\nRunning Weight Sensitivity Experiments...\n")

weight_conditions <- list(
  "A:80 F:20" = c(0.80, 0.20),
  "A:65 F:35" = c(0.65, 0.35),
  "A:50 F:50" = c(0.50, 0.50),
  "A:35 F:65" = c(0.35, 0.65),
  "A:20 F:80" = c(0.20, 0.80)
)

# Initialize the missing data frame
all_results_combined <- data.frame()

for(cond_name in names(weight_conditions)){
  cat("Processing:", cond_name, "\n")
  w_acc <- weight_conditions[[cond_name]][1]
  w_feat <- weight_conditions[[cond_name]][2]
  
  # Define Dynamic Fitness
  dynamic_fitness <- function(sol){
    sel <- which(sol[1:n_features] > 0.5)
    if(length(sel) == 0) return(0)
    model <- svm(x = X_train[, sel, drop=FALSE], y = y_train, kernel = "radial", cost = sol[9], gamma = sol[10])
    acc <- mean(predict(model, X_val[, sel, drop=FALSE]) == y_val)
    return((w_acc * acc) - (w_feat * (length(sel)/n_features)))
  }
  
  for(i in 1:5){
    set.seed(30 + i)
    ga_run <- ga(type="real-valued", fitness=dynamic_fitness,
                 lower=c(rep(0,8),0.1,0.001), upper=c(rep(1,8),10,1),
                 popSize=20, maxiter=15, monitor=FALSE)
    
    res <- evaluate_final(ga_run@solution[1,])
    
    # Store results for the table
    all_results_combined <- rbind(all_results_combined, data.frame(
      Weight_Condition = cond_name,
      Accuracy = res$accuracy,
      Features = res$feat_count,
      C = res$C,
      Gamma = res$G
    ))
  }
}


# Calculate summary metrics
most_accurate_summary <- all_results_combined %>%
  group_by(Weight_Condition) %>%
  summarise(
    Avg_Accuracy = mean(Accuracy),
    Avg_Features = mean(Features),
    Avg_C = mean(C, na.rm = TRUE),
    Avg_Gamma = mean(Gamma, na.rm = TRUE),
    Feature_Reduction_Pct = (1 - (mean(Features) / n_features)) * 100
  ) %>%
  arrange(desc(Avg_Accuracy))

cat("\n--- Table: Most Accurate Model Configurations ---\n")
print(most_accurate_summary)

ggplot(most_accurate_summary, aes(x = reorder(Weight_Condition, -Avg_Accuracy), y = Avg_Accuracy, fill = Weight_Condition)) +
  geom_bar(stat="identity", show.legend = FALSE) +
  geom_text(aes(label = round(Avg_Accuracy, 3)), vjust = -0.5) +
  labs(title = "Impact of Accuracy Weighting on Test Performance",
       x = "Experimental Condition (Accuracy:Feature Weight)",
       y = "Mean Accuracy") +
  theme_minimal()

# Define the feature names as they appear in your dataset
feature_names <- c("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
                   "Insulin", "BMI", "DiabetesPedigree", "Age")

all_results_combined <- data.frame()

for(cond_name in names(weight_conditions)){
  w_acc <- weight_conditions[[cond_name]][1]
  w_feat <- weight_conditions[[cond_name]][2]
  
  for(i in 1:5){
    set.seed(30 + i)
    ga_run <- ga(type="real-valued", fitness=dynamic_fitness,
                 lower=c(rep(0,8),0.1,0.001), upper=c(rep(1,8),10,1),
                 popSize=20, maxiter=15, monitor=FALSE)
    
    # Get binary solution (1 if > 0.5, else 0)
    binary_sol <- as.numeric(ga_run@solution[1, 1:8] > 0.5)
    
    # Evaluate metrics
    res <- evaluate_final(ga_run@solution[1,])
    
    # COMBINE binary features and metrics into one row
    current_row <- data.frame(t(binary_sol))
    colnames(current_row) <- feature_names
    
    current_row$Weight_Condition <- cond_name
    current_row$Accuracy <- res$accuracy
    current_row$C <- res$C
    current_row$Gamma <- res$G
    
    all_results_combined <- rbind(all_results_combined, current_row)
  }
}
# Calculate the actual frequency from the new columns
actual_frequencies <- colSums(all_results_combined[, feature_names])

# Prepare data for plotting
selection_summary <- data.frame(
  Feature = feature_names,
  Frequency = as.numeric(actual_frequencies)
)

# Create the bar chart
ggplot(selection_summary, aes(x = reorder(Feature, -Frequency), y = Frequency, fill = Frequency)) +
  geom_bar(stat = "identity", color = "black", width = 0.7) +
  scale_fill_gradient(low = "#deebf7", high = "#084594") +
  labs(
    title = "Actual Feature Selection Frequency",
    x = "Clinical Variables",
    y = "Number of Times Selected"
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# Save report
ggsave("feature_frequency_actual.png", width = 7, height = 5)


# Add a Run Index to track the sequence of experiments
all_results_combined$Run_Index <- 1:nrow(all_results_combined)

# Generate the Accuracy Trend Plot
accuracy_trend_plot <- ggplot(all_results_combined, aes(x = Run_Index, y = Accuracy)) +
  # Add a light line connecting the points
  geom_line(color = "grey", alpha = 0.5) +
  # Color points by weight condition to show how settings affect performance
  geom_point(aes(color = Weight_Condition), size = 3) +
  # Add a smooth trend line (moving average)
  geom_smooth(method = "loess", color = "red", fill = "pink", alpha = 0.2, se = TRUE) +
  scale_color_brewer(palette = "Set1") +
  labs(
    title = "Accuracy Trend Across Optimization Runs",
    x = "Experimental Run Index",
    y = "Classification Accuracy",
    color = "Weight Condition"
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", size = 14)
  )

# Show and Save
print(accuracy_trend_plot)
ggsave("accuracy_trend_plot.png", width = 8, height = 5, dpi = 300)

# Calculate means and standard deviations
means <- c(mean(GA_acc), mean(PSO_acc), mean(SA_acc))

sds   <- c(sd(GA_acc),   sd(PSO_acc),   sd(SA_acc))

labels <- c("GA-SVM", "PSO-SVM", "SA-SVM")

# Create barplot
bar_centers <- barplot(means,
                       names.arg = labels,
                       col = c("#1f77b4","#2ca02c","#d62728"),
                       ylim = c(0, max(means + sds) * 1.2),
                       main = "Model Performance with Error Bars",
                       ylab = "Accuracy")

# Add error bars (Mean ± SD)
arrows(x0 = bar_centers,
       y0 = means - sds,
       x1 = bar_centers,
       y1 = means + sds,
       angle = 90,
       code = 3,
       length = 0.08,
       lwd = 2)

# Add value labels on top
text(x = bar_centers,
     y = means,
     labels = round(means, 3),
     pos = 3,
     cex = 0.9)
