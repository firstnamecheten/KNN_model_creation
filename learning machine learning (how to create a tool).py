# Step 1: Import libraries
import pandas as pd             # Handle tables (dataset).
import numpy as np              # Math and arrays.
import seaborn as sns           # Pretty charts.
import matplotlib.pyplot as plt    # Make plots and graphs.
from matplotlib.colors import ListedColormap          # Colors for decision boundary plots.
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score        # Split data and do cross validation.
from sklearn.preprocessing import StandardScaler, LabelEncoder             # Scale features to same size. & Turn text labels (Low, Medium, High) into numbers.
from sklearn.neighbors import KNeighborsClassifier                         # KNN algorithm.
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier  # Tree‑based algorithms for comparison and feature importance.
from sklearn.naive_bayes import GaussianNB                                 # Naive Bayes algorithm.
from sklearn.svm import SVC                                                # Support Vector Machine algorithm.
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)    # Metrics to measure performance.
from sklearn.metrics import (classification_report, confusion_matrix) # Detailed results and error counts.
from sklearn.metrics import (roc_curve, precision_recall_curve)   # Curves for evaluation.
import matplotlib.ticker as ticker      # Control axis ticks in plots.

# Step 2: Load dataset
df = pd.read_csv(r"C:\Users\LENOVO\OneDrive\Desktop\cancer patient data sets.csv")

print("\n--- Dataset Info ---")
print(df.info())

# Show all columns when printing a DataFrame
pd.set_option("display.max_columns", None)

# Prevent line from breaking or wrapping so the DataFrame prints in one line
pd.set_option("display.width", None)

print("\n--- First 5 rows of Dataset ---")
print(df.head())

print("\n--- Summary Statistics (features on left) ---")
print(df.describe().T.round(2))

print("\n--- Class Distribution ---")
print(df.duplicated().sum())

print(df['Level'].value_counts())

# Step 3: Clean dataset
df.rename(columns=str.lower, inplace=True)
df.rename(columns={col: col.replace(" ", "_") for col in df.columns}, inplace=True)
df = df.drop(columns=['index','patient_id'], errors='ignore')

# Step 4: Encode target labels
label_encoder = LabelEncoder()
df["level"] = label_encoder.fit_transform(df["level"])  # Low=0, Medium=1, High=2

# Step 5: Split into features and labels
X = df.drop(columns="level").values
y = df["level"].values

print("\n--- First 5 rows of Dataset after cleaning ---")
print(df.head())

# Step 6: Feature importance (ExtraTrees)
et = ExtraTreesClassifier(random_state=42).fit(X, y)   # creates and trains an ExtraTreesClassifier model.

# Create a pandas Series for feature importance
feat_importances = pd.Series(et.feature_importances_, index=df.drop(columns="level").columns) # After training, the model creates a list & gives feature importance scores (how much each feature helps in prediction)

# Plot ExtraTrees Feature Importance
plt.figure(figsize=(10,6))
feat_importances.sort_values().plot.barh(color="orange")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using ExtraTreesClassifier")
plt.show()

# RandomForest Feature Importance
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)   # creates and trains an RandomForestClassifier model.
rf_importances = pd.Series(rf.feature_importances_, index=df.drop(columns="level").columns) # # After training, the model creates a list & gives feature importance scores (how much each feature helps in prediction)

plt.figure(figsize=(10,6))
rf_importances.sort_values().plot.barh(color="forestgreen")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using RandomForestClassifier")
plt.show()

# Step 6d: Combined Medical Feature Importance (ExtraTrees + RandomForest)
# Train both models
et = ExtraTreesClassifier(random_state=42).fit(X, y)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)

# Get importance scores
et_importances = pd.Series(et.feature_importances_, index=df.drop(columns="level").columns)
rf_importances = pd.Series(rf.feature_importances_, index=df.drop(columns="level").columns)

# Average the two importance scores
combined_importances = (et_importances + rf_importances) / 2

# Filter only medically validated features from "WHO"
medical_features = [
    "smoking","air_pollution","genetic_risk","coughing_of_blood",
    "wheezing","chest_pain","shortness_of_breath","chronic_lung_disease",
    "passive_smoker","fatigue","obesity","alcohol_use"
]
medical_importances = combined_importances[combined_importances.index.isin(medical_features)]  # This code keeps only the importance scores of medically validated features from the combined list.

# Plot combined medical feature importance
plt.figure(figsize=(10,6))
medical_importances.sort_values().plot.barh(color="steelblue")
plt.xlabel("Average Importance Score (ExtraTrees + RandomForest)")
plt.ylabel("Medically Validated Feature from WHO")
plt.title("Combined Medically validated Feature from WHO + Average Importance Score (ExtraTrees + RandomForest)")
plt.show()

# Update X and y to only use medical features (removing unimportant or noisy features so model gives more accurate results)
selected_features = list(medical_importances.index)
X = df[selected_features].values
y = df["level"].values


# Step 7: Stratified 60/20/20 split ensures balanced class distribution across train, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

# Step 8: Scale features so one feature does not dominate the other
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
            if score > best_score:
                best_score = score
                best_params = (n, w, p)

results_df = pd.DataFrame(results, columns=["k","weights","p","accuracy"])
# Show full parameter comparison table
print("\n--- Parameter Comparison Table ---")
print(results_df)

# Plot accuracy vs k for each combination of weights and p
plt.figure(figsize=(12,6))
for w in ["uniform","distance"]:
    for p in [1, 2]:
        subset = results_df[(results_df["weights"]==w) & (results_df["p"]==p)]
        plt.plot(subset["k"], subset["accuracy"], marker="o",
                 label=f"Weights={w}, p={p}")
plt.title("KNN Accuracy vs k (Validation Set)")
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy")
plt.xticks(range(1,21))   # force x-axis to show 1–20
plt.legend()
plt.show()

print("\nBest validation score:", best_score)
print("Best parameters (k, weights, p):", best_params)

# If you want to show the exact row from the table:
print("\nBest parameter row:")
print(results_df[(results_df["k"]==best_params[0]) &
                 (results_df["weights"]==best_params[1]) &
                 (results_df["p"]==best_params[2])])


# Step 9c: Comparative Survey of AI Approaches (including literature models)
gus_knn = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X_train, y_train)
gus_rf  = RandomForestClassifier(random_state=40).fit(X_train, y_train)
gus_svm = SVC(random_state=40).fit(X_train, y_train)
gus_nb  = GaussianNB().fit(X_train, y_train)

my_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
rf      = RandomForestClassifier(random_state=42).fit(X_train, y_train)
et      = ExtraTreesClassifier(random_state=42).fit(X_train, y_train)

# Accuracy values from literature review (fixed numbers from papers)
moon_jetawat_knn_acc   = 0.95
shoewu_knn_acc         = 0.87
rahmani_katouli_knn_acc= 0.9865
xin_you_knn_acc        = 0.90

comparison = pd.DataFrame({
    "Algorithm": [
        "Gus KNN","Gus RF","Gus SVM","Gus NB",
        "My KNN (untuned)","My RF","My ET",
        "Moon & Jetawat KNN (2024)",
        "Shoewu KNN (2025)",
        "Rahmani & Katouli KNN (2019)",
        "Xin You KNN (2024)"
    ],
    "Accuracy": [
        gus_knn.score(X_test,y_test), gus_rf.score(X_test,y_test),
        gus_svm.score(X_test,y_test), gus_nb.score(X_test,y_test),
        my_knn.score(X_test,y_test), rf.score(X_test,y_test), et.score(X_test,y_test),
        moon_jetawat_knn_acc, shoewu_knn_acc, rahmani_katouli_knn_acc, xin_you_knn_acc
    ],
    "Interpretability": [
        "Medium","Low","Hard","Easy",
        "Medium","Low","Low",
        "Medium","Medium","Medium","Medium"
    ],
    "Scalability": [
        "Low","High","Slow","Fast",
        "Low","High","High",
        "Low","Low","Low","Low"
    ],
    "Uncertainty Handling": [
        "Weak","Strong","Good","Weak",
        "Weak","Strong","Strong",
        "Weak","Weak","Weak","Weak"
    ]
})

print("\n--- Comparative Survey of AI Approaches (Including Literature) ---")
print(comparison)


# Step 10: Train final tuned KNN
best_knn = KNeighborsClassifier(n_neighbors=best_params[0], weights=best_params[1], p=best_params[2])
best_knn.fit(np.vstack((X_train,X_val)), np.hstack((y_train,y_val)))

# Step 11: Test tuned KNN
y_pred = best_knn.predict(X_test)
print("Final Test Accuracy:", accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

results_table = pd.DataFrame({
    "Accuracy": [accuracy_score(y_test,y_pred)],
    "Precision (macro)": [precision_score(y_test,y_pred,average="macro")],
    "Recall (macro)": [recall_score(y_test,y_pred,average="macro")],
    "F1-score (macro)": [f1_score(y_test,y_pred,average="macro")]
}, index=["Tuned KNN"])
print("\n--- Results Table ---")
print(results_table.round(3))

# Step 11b: 5-Fold Cross Validation Reliability Check using tuned KNN model
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(best_knn, X, y, cv=cv, scoring="accuracy")

print("\n--- 5-Fold Cross Validation ---")
print("Cross-validation scores:", scores)
print("Mean CV accuracy:", scores.mean())


# Step 12: Confusion Matrix created by tuned KNN model to show results of the 20% test set
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                 xticklabels=["Low","Medium","High"],
                 yticklabels=["Low","Medium","High"],
                 cbar=True)

plt.title("Confusion Matrix - Tuned KNN")
plt.xlabel("Predicted Vales")
plt.ylabel("Actual Values")

# Add thin outer border around the heatmap
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(1)   # thin border
    spine.set_color("black")

# Add thin outer border around the colorbar
cbar = ax.collections[0].colorbar
cbar.outline.set_visible(True)
cbar.outline.set_linewidth(1)   # thin border
cbar.outline.set_edgecolor("black")

plt.show()

# Step 13: ROC Curve checks class separation ability.
y_prob = best_knn.predict_proba(X_test)
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    if np.sum(y_test == i) == 0:   # skip missing classes
        continue
    fpr, tpr, _ = roc_curve(y_test == i, y_prob[:, i])
    plt.plot(fpr, tpr, label=f"Class {i}")
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve - Tuned KNN")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Step 14: Precision-Recall Curve checks balance between precision and recall.
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    if np.sum(y_test == i) == 0:   # skip missing classes
        continue
    prec, rec, _ = precision_recall_curve(y_test == i, y_prob[:, i])
    plt.plot(rec, prec, label=f"Class {i}")
plt.title("Precision-Recall Curve - Tuned KNN")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()

# Step 15: Comparative Bar Chart (Scholars/Researchers/Academics vs Mine)
literature_models = {
    "Moon & Jetawat KNN (2024)": 0.95,
    "Shoewu KNN (2025)": 0.87,
    "Rahmani & Katouli KNN (2019)": 0.9865,
    "Xin You KNN (2024)": 0.90,
    "My Tuned KNN": accuracy_score(y_test, y_pred)
}
plt.figure(figsize=(10,6))
plt.bar(literature_models.keys(), literature_models.values(),
        color=['#6495ED','#1E90FF','#90EE90','#87CEEB','yellow'])
plt.title("Comparison of Literature Review KNN vs My Tuned KNN")
plt.ylabel("Accuracy")
plt.ylim(0.8,1.05)
plt.xticks(rotation=30, ha="right")
plt.show()


# Step 16: Decision Boundaries (2D visualization)
def plot_decision_boundaries(X, y, model, feature_names, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    cmap_light = ListedColormap(['#87CEEB','#4682B4','#1E90FF'])
    cmap_bold = ['navy','blue','deepskyblue']

    for i, (f1, f2) in enumerate(pairs):
        X2 = X[:, [f1, f2]]
        model.fit(X2, y)

        # Mesh grid
        x_min, x_max = X2[:,0].min()-1, X2[:,0].max()+1
        y_min, y_max = X2[:,1].min()-1, X2[:,1].max()+1
        xx, yy = np.meshgrid(np.arange(x_min,x_max,0.1),
                             np.arange(y_min,y_max,0.1))

        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).astype(float).reshape(xx.shape)

        # Plot decision boundary
        axes[i].contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
        sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=y,
                        palette=cmap_bold, edgecolor='k', ax=axes[i])

        axes[i].set_xlabel(feature_names[f1])
        axes[i].set_ylabel(feature_names[f2])
        axes[i].set_title(f"Decision Boundary ({feature_names[f1]} vs {feature_names[f2]})")

        # Force integer ticks (shows odd numbers too)
        axes[i].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        axes[i].yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout(pad=4.0)
    plt.show()

# Usage
feature_names = list(selected_features)
pairs = [
    (feature_names.index("smoking"), feature_names.index("air_pollution")),
    (feature_names.index("genetic_risk"), feature_names.index("obesity")),
    (feature_names.index("passive_smoker"), feature_names.index("wheezing")),
    (feature_names.index("chest_pain"), feature_names.index("shortness_of_breath"))
]
plot_decision_boundaries(X, y, best_knn, feature_names, pairs)


