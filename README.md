# Quarantine Triage AI

A personal machine learning project inspired by the Steam game *Quarantine Zone*, exploring how classification algorithms can be used to identify infected individuals based on observable symptoms.

## Project Overview

In Quarantine Zone, players are responsible for examining survivors and deciding whether they should be admitted into a survivor camp, placed into quarantine or classified as zombies.

I wanted to explore whether machine learning could replicate the player and make perfect decisions, particularly when symptoms overlap between healthy and infected individuals.

Rather than focusing purely on classification accuracy, the project prioritises identifying infected individuals, as allowing an infected person into the survivor camp is considered a more significant failure than unnecessarily quarantining a healthy individual.

## Technologies Used

- Python
- Pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn

## Dataset Generation - generation.py

As I did not have access to an existing dataset from the game, I developed a synthetic dataset generator to simulate 1,000 individuals with varying symptoms and infection statuses.

Each individual is represented by 11 binary features, including:

- Red and yellow eyes
- Skin cuts and bruising
- Bite marks and necrosis
- Skin rashes
- Abnormal temperature
- Abnormal pulse

Symptoms are generated using different probability distributions depending on whether an individual is infected.

Some symptoms, such as bruising and skin cuts, can occur naturally in both healthy and infected individuals. This introduces uncertainty into the dataset and prevents every symptom from being a direct indicator of infection.

Logical constraints are also implemented to maintain consistency within the generated data. For example, an individual cannot simultaneously have red and yellow eyes, and healthy individuals cannot have bite marks or necrosis.

The generated dataset is exported to quarantine_dataset.csv for use during model training.

## Machine Learning - quarantine_triage.py

Three classification algorithms were implemented and compared:

Model / Reason for Selection 
Decision Tree, Provides an interpretable approach to classification through feature-based decisions.
Random Forest, Combines multiple decision trees to reduce reliance on a single tree and potentially improve generalisation.
Bernoulli Naive Bayes, Particularly suitable for this dataset because the input features are binary.

Before training, the dataset is checked for missing values, class distribution and non-binary features.

### Model Evaluation

Stratified five-fold cross-validation is used to evaluate each model across different subsets of the dataset while maintaining the relative distribution of healthy and infected individuals.

The primary evaluation metric is recall, which measures the proportion of infected individuals successfully identified by the model.

Recall was selected because the consequences of false negatives and false positives are not considered equal within this scenario.

### Probability-Based Triage

Although the models perform binary classification, their predicted probabilities are used to produce three possible triage decisions.

Predicted Infection Probability / Decision 
Below 15% / Survivor Camp 
15% to below 95% / Quarantine 
95% or above / Zombie 

The infection detection threshold was reduced from the conventional 50% to 15% to prioritise identifying potentially infected individuals.

This introduces a trade-off between detecting more infections and unnecessarily quarantining healthy individuals.

### Data Visualisation

Matplotlib and Seaborn are used to visualise and compare the behaviour of each classification model.

The project generates:

- Triage decision heatmaps comparing actual infection statuses against predicted decisions.
- Recall and missed infection rates.
- Symptom importance comparisons across the three models.

Decision Tree and Random Forest feature importance values are obtained directly from the trained models. For Bernoulli Naive Bayes, the difference between class-specific feature log-probabilities is used to explore how symptoms are associated with infection.

## Limitations

This project uses synthetic data based on manually defined probabilities rather than observations collected directly from the game.

Consequently, model performance reflects the assumptions made during dataset generation and does not necessarily represent performance within the actual game.

The decision thresholds were manually selected, and the predicted probabilities have not been calibrated.

## Running the Project

Install the required Python libraries:
pip install pandas numpy scikit-learn matplotlib seaborn

Generate the synthetic dataset:
python generation.py

Train and evaluate the classification models:
python quarantine_triage.py

## Reflection

This project was developed as an independent exploration of machine learning outside my university assignments.

It allowed me to experiment with synthetic dataset generation, model comparison, cross-validation and probability-based decision-making while applying machine learning to a problem I found personally interesting.

One of the main concepts explored was how the suitability of a classification model depends not only on its predictive performance but also on the consequences of incorrect predictions.

## License

This project is licensed under the MIT License.
