import pandas as pd

import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt

import seaborn as sns

data = pd.read_csv("quarantine_dataset.csv") # required dataset 

# quick sanity check before doing anything else
print(data.isnull().sum().sum(), "missing values")

infected_counts = data["infected"].value_counts(normalize=True) * 100
print(f"Healthy: {infected_counts[0]:.1f}% | Infected: {infected_counts[1]:.1f}%")
# not perfectly balanced but not bad

# BernoulliNB expects binary features so just double check for clarity
features = data.drop(columns=["infected"])
non_binary_features = [col for col in features.columns if not set(features[col].unique()).issubset({0, 1})]
assert not non_binary_features, f"non-binary columns found: {non_binary_features}"

X = data.drop(columns=["infected"])
y = data["infected"]

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "Naive Bayes (Bernoulli)": BernoulliNB()
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
THRESHOLD = 0.15  # lowered this from the default 0.5, would rather over-quarantine than miss a case

for model_name, model in models.items():
    fold_recalls = []
    fold_failures = []

    for train_idx, test_idx in skf.split(X, y):
        X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
        y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train_fold, y_train_fold)
        prob_infected = model.predict_proba(X_test_fold)[:, 1]

        total_infected_fold = sum(y_test_fold == 1)
        caught_infected = sum((p >= THRESHOLD) and (a == 1) for p, a in zip(prob_infected, y_test_fold))
        catastrophic_failures = total_infected_fold - caught_infected

        fold_recalls.append((caught_infected / total_infected_fold) * 100)
        fold_failures.append((catastrophic_failures / total_infected_fold) * 100)

    print(f"\n{model_name}")
    print(f"  Recall: {np.mean(fold_recalls):.2f}% (+/- {np.std(fold_recalls):.2f})")
    print(f"  Missed cases: {np.mean(fold_failures):.2f}% (+/- {np.std(fold_failures):.2f})")

# ---- single split just to visualize what the triage actually looks like ----

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle('Triage System Performance', fontsize=16)

ordered_columns = ['Survivor Camp', 'Quarantine', 'Zombie']

for idx, (model_name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    prob_infected = model.predict_proba(X_test)[:, 1]

    triage_decisions = []
    for p in prob_infected:
        if p >= 0.95:
            triage_decisions.append('Zombie')
        elif p >= THRESHOLD:
            triage_decisions.append('Quarantine')
        else:
            triage_decisions.append('Survivor Camp')

    cm_game = pd.crosstab(y_test, triage_decisions, rownames=['Actual Reality'], colnames=['Game Decision'])
    cm_game = cm_game.reindex(columns=ordered_columns, fill_value=0)
    cm_game.index = ['Actually Healthy', 'Actually Infected']

    caught_infected = cm_game.loc['Actually Infected', 'Quarantine'] + cm_game.loc['Actually Infected', 'Zombie']
    visual_recall = (caught_infected / cm_game.loc['Actually Infected'].sum()) * 100

    sns.heatmap(cm_game, annot=True, fmt='d', cmap='Purples', ax=axes[idx])
    axes[idx].set_title(f'{model_name}\n(Recall: {visual_recall:.2f}%)')

plt.tight_layout()
plt.show()

# feature importance - Decision trees and Random forests give this natively, NB doesn't have the same concept
# so using the log-prob difference between classes as a rough stand-in
dt_importance = models["Decision Tree"].feature_importances_
rf_importance = models["Random Forest"].feature_importances_
nb_model = models["Naive Bayes (Bernoulli)"]
nb_importance = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]

importance_df = pd.DataFrame({
    'Symptom': X.columns,
    'Decision Tree': dt_importance / dt_importance.max(),
    'Random Forest': rf_importance / rf_importance.max(),
    'Naive Bayes': nb_importance  # leaving this unnormalised, max isn't really meaningful here since it's log-odds not a proportion
})

importance_df = importance_df.sort_values(by='Random Forest', ascending=True)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Symptom Importance Across Models", fontsize=16)

axes[0].barh(importance_df['Symptom'], importance_df['Decision Tree'], color='darkred')
axes[0].set_title('Decision Tree')

axes[1].barh(importance_df['Symptom'], importance_df['Random Forest'], color='forestgreen')
axes[1].set_title('Random Forest')

axes[2].barh(importance_df['Symptom'], importance_df['Naive Bayes'], color='indigo')
axes[2].set_title('Naive Bayes (log-odds, not normalised)')

plt.tight_layout()
plt.show()
