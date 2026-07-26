# Step 1: Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from matplotlib.colors import ListedColormap
import matplotlib.ticker as ticker
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score


# Step 2: Load dataset
df = pd.read_csv(r"C:\Users\LENOVO\OneDrive\Desktop\cancer patient data sets.csv")

# Step 3: Clean dataset
df.rename(columns=str.lower, inplace=True)
df.rename(columns={col: col.replace(" ", "_") for col in df.columns}, inplace=True)

# Step 4: Inspect dataset
print("\n--- Dataset Info ---")
print(df.info())                # column types + missing values per column
pd.set_option("display.max_columns", None)   # show all columns
pd.set_option("display.width", None)         # prevent line wrapping
print("\n--- Summary Statistics (features on left) ---")
print(df.describe().T.round(2))   # transpose + round for readability

print("\n--- First 5 Rows ---")
print(df.head())                # quick look at top 5 rows in the dataset

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())    # count duplicates
print("\n--- Class Distribution ---")
print(df['level'].value_counts())  # Low/Medium/High counts (to see if the dataset haas balanced classes or not)

df = df.drop(columns=['index','patient_id'], errors='ignore')

# Pie chart of class distribution
plt.figure(figsize=(6,6))
df['level'].value_counts().plot.pie(
    autopct='%1.1f%%',
    colors=['salmon','gold','lightgreen'],
    startangle=90,
    labels=["High","Medium","Low"]
)
plt.title("Class Distribution of Lung Cancer Risk Levels")
plt.ylabel("")
plt.show()

# Encode target labels
label_encoder = LabelEncoder()
df["level"] = label_encoder.fit_transform(df["level"])  # Low=0, Medium=1, High=2


# Get counts in the correct order
counts = df['level'].value_counts().reindex(["Low","Medium","High"])

# checking for cleaned data in first 5 rows of the dataset
print("\n--- First 5 Rows ---")
print(df.head())

# Histograms
colors = sns.color_palette("husl", len(df.drop(columns=['level']).columns))
for i, col in enumerate(df.drop(columns=['level']).columns):
    plt.figure()
    sns.histplot(df[col], kde=True, color=colors[i])
    plt.title(f"Histogram of {col}")
    plt.show()


# Boxplot
plt.figure(figsize=(8,14))
sns.boxplot(data=df.drop("level", axis=1), orient="v", whis=[0,100])
plt.title("Box Plots of Features")
plt.xlabel("Features")
plt.ylabel("Value")
plt.xticks(rotation=90)
plt.show()


# 3. Scatter matrix of selected feature pairs
pairs = [
    ("coughing_of_blood", "age"),
    ("obesity", "age"),
    ("passive_smoker", "age"),
    ("wheezing", "age"),
    ("fatigue", "age")
]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

# Define custom palette for Level: 0=green, 1=yellow, 2=red
custom_palette = {0: "green", 1: "yellow", 2: "red"}


for i, (x_feat, y_feat) in enumerate(pairs):
    if x_feat in df.columns and y_feat in df.columns:
        sns.scatterplot(
            x=x_feat, y=y_feat, hue="level", data=df,
            palette=custom_palette, ax=axes[i]
        )
        axes[i].set_title(f"{x_feat} vs {y_feat}", fontsize=12)
        axes[i].set_xlabel(x_feat, fontsize=10)
        axes[i].set_ylabel(y_feat, fontsize=10)
        axes[i].legend(title="Risk Level", loc="best")

        # Force integer ticks on x-axis
        axes[i].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    else:
        axes[i].text(0.5, 0.5, f"Missing column:\n{x_feat} or {y_feat}",
                     ha="center", va="center", fontsize=12)
        axes[i].set_axis_off()

# Remove unused subplot
for j in range(len(pairs), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout(pad=4.0)
plt.show(block=True)


# Correlation heatmap
plt.figure(figsize=(14,10))
ax = sns.heatmap(df.corr(), cmap="PuBu", annot=True, fmt=".2f")
plt.title("Correlation Heatmap of Patient Features")
plt.xlabel("Features (X-axis)")
plt.ylabel("Features (Y-axis)")

# Get the colorbar from the heatmap
cbar = ax.collections[0].colorbar

# Add border around the color bar
cbar.outline.set_visible(True)
cbar.outline.set_linewidth(0.5)
cbar.outline.set_edgecolor("black")

plt.show()


# Step 5: Feature importance
X_all = df.drop("level", axis=1)
y_all = df["level"]

et = ExtraTreesClassifier(random_state=42).fit(X_all, y_all)
importances = et.feature_importances_
plt.figure(figsize=(10,6))
plt.barh(X_all.columns, importances, color=sns.color_palette("husl", len(X_all.columns)))
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using ExtraTreesClassifier")
plt.gca().invert_yaxis()
plt.show()

rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_all, y_all)
importances = rf.feature_importances_
plt.figure(figsize=(10,6))
plt.barh(X_all.columns, importances, color=sns.color_palette("tab20", len(X_all.columns)))
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using RandomForestClassifier")
plt.gca().invert_yaxis()
plt.show()


# Step 6: Select medically validated features
medical_features = [
    "smoking", "air_pollution", "genetic_risk", "coughing_of_blood",
    "wheezing", "chest_pain", "shortness_of_breath", "chronic_lung_disease",
    "passive_smoker", "fatigue", "obesity", "alcohol_use"
]
feat_importances = pd.Series(et.feature_importances_, index=X_all.columns)
selected_features = [f for f in feat_importances.sort_values(ascending=False).index if f in medical_features]
print("Selected Features:", selected_features)

X = df[selected_features].values
y = df["level"].values

# Step 7: Stratified 60/20/20 split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

# Step 8: Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# Step 9: Hyperparameter tuning for KNN
best_score, best_params = 0, None
results = []

for n in range(1, 21):
    for w in ["uniform", "distance"]:
        for p in [1, 2]:
            knn = KNeighborsClassifier(n_neighbors=n, weights=w, p=p)
            knn.fit(X_train, y_train)
            score = knn.score(X_val, y_val)
            results.append((n, w, p, score))

            # update best_params when score is better
            if score > best_score:
                best_score = score
                best_params = (n, w, p)

# Convert results into a DataFrame
results_df = pd.DataFrame(results, columns=["k", "weights", "p", "accuracy"])
print("Parameter comparison table:")
# Show only the top results (accuracy = 1.0)
print(results_df[results_df["accuracy"] == 1.0])


print("Best validation score:", best_score)

if best_params is not None:
    k, weight, p = best_params
    metric = "Manhattan" if p == 1 else "Euclidean"
    print(f"Best parameters: k = {k}, weight = {weight}, distance metric = {metric}")


# Train other models (your side)
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_acc = rf.score(X_test, y_test)

et = ExtraTreesClassifier(random_state=42)
et.fit(X_train, y_train)
et_acc = et.score(X_test, y_test)

# ------- GusLovesMath work -----------------------
X_train_gus, X_test_gus, y_train_gus, y_test_gus = train_test_split(X, y, test_size=0.3, random_state=40)

# Gus KNN
gus_knn = KNeighborsClassifier(n_neighbors=3, weights='distance')
gus_knn.fit(X_train_gus, y_train_gus)
gus_knn_acc = gus_knn.score(X_test_gus, y_test_gus)

# Gus Random Forest
gus_rf = RandomForestClassifier(random_state=40)
gus_rf.fit(X_train_gus, y_train_gus)
gus_rf_acc = gus_rf.score(X_test_gus, y_test_gus)

# Gus SVM
gus_svm = SVC(random_state=40)
gus_svm.fit(X_train_gus, y_train_gus)
gus_svm_acc = gus_svm.score(X_test_gus, y_test_gus)

# Gus Naive Bayes
gus_nb = GaussianNB()
gus_nb.fit(X_train_gus, y_train_gus)
gus_nb_acc = gus_nb.score(X_test_gus, y_test_gus)

# Step 9c: Comparative Survey of AI Approaches
comparison = pd.DataFrame({
    "Algorithm": [
        "Gus KNN", "Gus RandomForest", "Gus SVM", "Gus Naive Bayes",
        "My Tuned KNN", "My RandomForest", "My ExtraTrees"
    ],
    "Accuracy": [
        gus_knn_acc, gus_rf_acc, gus_svm_acc, gus_nb_acc,
        best_score, rf_acc, et_acc
    ],
    "Interpretability": [
        "Medium", "Low", "Hard", "Easy",
        "Medium", "Low", "Low"
    ],
    "Scalability": [
        "Low", "High", "Slow", "Fast",
        "Low", "High", "High"
    ],
    "Uncertainty Handling": [
        "Weak", "Strong", "Good", "Weak",
        "Weak", "Strong", "Strong"
    ]
})

print("\n--- Comparative Survey of AI Approaches ---")
print(comparison)


# 5-fold cross-validation for KNN
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

knn = KNeighborsClassifier(n_neighbors=best_params[0],
                           weights=best_params[1],
                           p=best_params[2])

scores = cross_val_score(knn, X, y, cv=cv, scoring='accuracy')
print("Cross-validation scores:", scores)
print("Mean CV accuracy:", scores.mean())

# Step 10: Train final tuned KNN
best_knn = KNeighborsClassifier(n_neighbors=best_params[0], weights=best_params[1], p=best_params[2])
best_knn.fit(np.vstack((X_train, X_val)), np.hstack((y_train, y_val)))

# Step 11: Evaluate tuned KNN
y_pred = best_knn.predict(X_test)
print("Final Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Step 11b: Results Table
results_table = pd.DataFrame({
    "Accuracy": [accuracy_score(y_test, y_pred)],
    "Precision (macro)": [precision_score(y_test, y_pred, average='macro')],
    "Recall (macro)": [recall_score(y_test, y_pred, average='macro')],
    "F1-score (macro)": [f1_score(y_test, y_pred, average='macro')]
}, index=["Tuned KNN"])

print("\n--- Results Table ---")
print(results_table.round(3))


# Step 12: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))

# assign heatmap to ax
ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                 xticklabels=["Low","Medium","High"],
                 yticklabels=["Low","Medium","High"])

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Add outer border around the heatmap
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1)
    spine.set_color("black")

# Add outer border around the colorbar
cbar = ax.collections[0].colorbar
cbar.outline.set_visible(True)
cbar.outline.set_linewidth(1)
cbar.outline.set_edgecolor("black")

plt.show()

# Step 13: ROC Curve
y_prob = best_knn.predict_proba(X_test)
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    fpr, tpr, _ = roc_curve(y_test == i, y_prob[:, i])
    plt.plot(fpr, tpr, label=f"Class {i}")
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Step 14: Precision-Recall Curve
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    prec, rec, _ = precision_recall_curve(y_test == i, y_prob[:, i])
    plt.plot(rec, prec, label=f"Class {i}")
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()

# Step 15: Comparison bar chart Gus vs Yours + Literature Review
# Literature review KNN accuracies (from your Chapter 2)
moon_jetawat_knn_acc = 0.95   # Moon & Jetawat (2024)
shoewu_knn_acc = 0.87         # Shoewu et al. (2025)
rahmani_katouli_knn_acc = 0.9865  # Rahmani & Katouli (2019)
xin_you_knn_acc = 0.90        # Xin You (2024) - runtime efficient but not top accuracy (approx)

models = {
    "Moon & Jetawat KNN (2024)": moon_jetawat_knn_acc,
    "Shoewu KNN (2025)": shoewu_knn_acc,
    "Rahmani & Katouli KNN (2019)": rahmani_katouli_knn_acc,
    "Xin You KNN (2024)": xin_you_knn_acc,
    "Gus KNN": gus_knn_acc,
    "My Tuned KNN": accuracy_score(y_test, y_pred),
}

plt.figure(figsize=(12,6))
plt.bar(models.keys(), models.values(),
        color=['#6495ED','#1E90FF','#90EE90','#87CEEB','orange','yellow'])
plt.title("Comparison of Literature Review KNN vs Gus vs My Tuned KNN")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0.8,1.05)  # show up to 100%
plt.xticks(rotation=30, ha="right")
plt.show()



# 2D decision boundary plot
def plot_decision_boundaries(X, y, model, feature_names, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))  # 2x2 grid
    axes = axes.flatten()

    cmap_light = ListedColormap(['#87CEEB', '#4682B4', '#1E90FF'])
    cmap_bold = ['navy', 'blue', 'deepskyblue']

    for i, (f1, f2) in enumerate(pairs):
        X2 = X[:, [f1, f2]]
        model.fit(X2, y)

        # Mesh grid
        x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
        y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                             np.arange(y_min, y_max, 0.1))

        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        # Plot on subplot
        axes[i].contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
        sns.scatterplot(x=X2[:, 0], y=X2[:, 1], hue=y,
                        palette=cmap_bold, edgecolor='k', ax=axes[i])

        axes[i].set_xlabel(feature_names[f1])
        axes[i].set_ylabel(feature_names[f2])
        axes[i].set_title(f"Decision Boundary ({feature_names[f1]} vs {feature_names[f2]})")

        # Force integer ticks (shows odd numbers too)
        axes[i].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        axes[i].yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout(pad=4.0)
    plt.show()

# Define feature_names properly
feature_names = list(selected_features)

# Usage with your 4 pairs
pairs = [
    (feature_names.index("smoking"), feature_names.index("air_pollution")),
    (feature_names.index("genetic_risk"), feature_names.index("obesity")),
    (feature_names.index("passive_smoker"), feature_names.index("wheezing")),
    (feature_names.index("chest_pain"), feature_names.index("shortness_of_breath"))
]

plot_decision_boundaries(X, y, best_knn, feature_names, pairs)




