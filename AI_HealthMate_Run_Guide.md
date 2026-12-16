AI HealthMate - Complete Run Guide

This file contains the commands required to run the AI HealthMate
project and its Federated Learning experiment.

Project root:

C:\Users\dhiva\Desktop\AI HealthMate

1. MAIN AI HEALTHMATE APPLICATION

What is this used for?

These commands start the actual AI HealthMate application.

The application contains:

FastAPI backend

Next.js frontend

Disease prediction

Top-3 disease predictions

Health recommendations

Architecture:

Browser
|
v
Next.js Frontend
|
| API Request
v
FastAPI Backend
|
v
AI HealthMate ML System
|
+--> Disease Prediction
|
+--> Recommendations

1.1 Open the project root

cd "C:\Users\dhiva\Desktop\AI HealthMate"

1.2 Start the FastAPI backend

What is this used for?

This starts the backend API that handles prediction requests and
communicates with the AI HealthMate ML system.

Run:

python backend/main.py

Keep this terminal running.

1.3 Start the Next.js frontend

What is this used for?

This starts the user interface of AI HealthMate.

Open a SECOND terminal.

Run:

cd "C:\Users\dhiva\Desktop\AI HealthMate\frontend"
npm run dev

Then open the URL shown in the terminal.

Normally:

http://localhost:3000

2. FEDERATED LEARNING EXPERIMENT

What is this used for?

This is a separate experimental module that demonstrates Federated
Learning using three simulated hospital clients.

The workflow is:

Original Dataset
|
v
Three Simulated Hospitals
|
+-------------------+
| |
v v
Hospital 1 Hospital 2 Hospital 3
Local Data Local Data Local Data
| | |
v v v
Local Model Local Model Local Model
| | |
+-------------------+-----------------------+
|
v
FedAvg
|
v
Global Model
|
v
Multiple Rounds
|
v
Evaluation
|
v
Model Comparison

Go to the project root before running the Federated Learning commands:

cd "C:\Users\dhiva\Desktop\AI HealthMate"

3. CREATE HOSPITAL DATASETS

File

federated_learning/create_hospital_datasets.py

What is this code used for?

This script takes the original AI HealthMate dataset and divides it into
three non-overlapping simulated hospital datasets.

It creates:

federated_learning/data/hospital_1.csv
federated_learning/data/hospital_2.csv
federated_learning/data/hospital_3.csv

Run:

python federated_learning/create_hospital_datasets.py

4. PREPARE HOSPITAL DATA

File

federated_learning/prepare_hospital_data.py

What is this code used for?

This script:

Loads the three hospital datasets

Creates a common disease-label mapping

Separates features and target

Performs train/test splitting

Creates training and testing files for every hospital

Run:

python federated_learning/prepare_hospital_data.py

Generated files are stored in:

federated_learning/prepared_data/

5. TEST THE FEDERATED NEURAL NETWORK

File

federated_learning/models/local_model.py

What is this code used for?

This defines the common neural-network architecture used by every
simulated hospital.

Architecture:

230 Input Features
|
v
Dense 128 + ReLU
|
v
Dropout 0.2
|
v
Dense 64 + ReLU
|
v
Dense 100 + Softmax
|
v
100 Disease Classes

Run:

python federated_learning/models/local_model.py

6. TRAIN LOCAL HOSPITAL MODELS

File

federated_learning/train_local.py

What is this code used for?

This trains a separate neural-network model at each simulated hospital.

The three local models are:

Hospital 1 Local Model
Hospital 2 Local Model
Hospital 3 Local Model

Configuration:

Local epochs = 5
Batch size = 64

Run:

python federated_learning/train_local.py

Models are saved under:

federated_learning/local_models/

7. PERFORM ONE-TIME FEDAVG

File

federated_learning/fedavg.py

What is this code used for?

This script performs Federated Averaging.

The local model parameters are combined using weighted averaging.

Conceptually:

Hospital 1 Model ----\
Hospital 2 Model -----+----> Weighted FedAvg ----> Global Model
Hospital 3 Model ----/

Run:

python federated_learning/fedavg.py

8. RUN MULTI-ROUND FEDERATED LEARNING

File

federated_learning/federated_training.py

What is this code used for?

This is the main Federated Learning training experiment.

It performs:

Round 1
Local Training
|
FedAvg
|
Global Model

Round 2
Local Training
|
FedAvg
|
Global Model

...

Round 5
Local Training
|
FedAvg
|
Final Global Model

Configuration:

Number of federated rounds = 5
Local epochs per round = 2
Batch size = 64

Run:

python federated_learning/federated_training.py

Global models are saved under:

federated_learning/global_models/

9. EVALUATE FEDERATED MODELS

File

federated_learning/evaluate_federated.py

What is this code used for?

This evaluates the global model after each federated round.

It calculates:

Accuracy

Macro Precision

Macro Recall

Macro F1

Weighted F1

Classification reports

Confusion matrices

Run:

python federated_learning/evaluate_federated.py

Results are saved under:

federated_learning/results/

10. ANALYZE THE CONFUSION MATRIX

File

federated_learning/analyze_confusion_matrix.py

What is this code used for?

This analyzes the final global model's 100-class confusion matrix.

It generates:

Per-disease performance

Recall for each disease

Top-performing disease classes

Lowest-performing disease classes

Confusion matrix visualization

Run:

python federated_learning/analyze_confusion_matrix.py

Generated files include:

federated_learning/results/final_global_per_class_results.csv

and:

federated_learning/results/plots/final_global_confusion_matrix.png

11. COMPARE CENTRALIZED AND FEDERATED MODELS

File

federated_learning/compare_models.py

What is this code used for?

This compares the existing centralized Random Forest baseline with the
Federated Learning experiment.

The centralized model is NOT modified by this script.

The comparison includes:

Centralized Random Forest
VS
Federated Global Neural Network

Run:

python federated_learning/compare_models.py

12. CREATE FEDERATED ROUND PLOTS

File

federated_learning/plot_federated_results.py

What is this code used for?

This creates visualizations showing how federated performance changes
across rounds.

It generates:

federated_learning/results/plots/federated_accuracy_by_round.png
federated_learning/results/plots/federated_f1_by_round.png

Run:

python federated_learning/plot_federated_results.py

13. CREATE FINAL EXPERIMENTAL RESULTS

File

federated_learning/create_final_results.py

What is this code used for?

This creates the final summary of the Federated Learning experiment.

It combines:

Centralized Random Forest baseline

Hospital 1 local model

Hospital 2 local model

Hospital 3 local model

Federated global model

Federated round results

Run:

python federated_learning/create_final_results.py

Generated files:

federated_learning/results/final_model_comparison.csv
federated_learning/results/final_federated_round_results.csv
federated_learning/results/final_experimental_results.txt

14. COMPLETE FEDERATED LEARNING COMMAND SEQUENCE

What is this used for?

If you want to run the complete Federated Learning experiment from the
beginning, use these commands in this order.

First:

cd "C:\Users\dhiva\Desktop\AI HealthMate"

Then:

python federated_learning/create_hospital_datasets.py

python federated_learning/prepare_hospital_data.py

python federated_learning/models/local_model.py

python federated_learning/train_local.py

python federated_learning/fedavg.py

python federated_learning/federated_training.py

python federated_learning/evaluate_federated.py

python federated_learning/analyze_confusion_matrix.py

python federated_learning/compare_models.py

python federated_learning/plot_federated_results.py

python federated_learning/create_final_results.py

15. IMPORTANT: NORMAL PROJECT DEMONSTRATION

What is this used for?

For a project review or demo, you normally do NOT need to retrain the
Federated Learning models.

The main application can be demonstrated using:

Terminal 1 - Backend

cd "C:\Users\dhiva\Desktop\AI HealthMate"
python backend/main.py

Terminal 2 - Frontend

cd "C:\Users\dhiva\Desktop\AI HealthMate\frontend"
npm run dev

Then open:

http://localhost:3000

16. IF YOU NEED TO SHOW THE FEDERATED EXPERIMENT

What is this used for?

During a review, explain the Federated Learning pipeline instead of
unnecessarily retraining everything.

Original Dataset
|
v
Split into 3 Simulated Hospitals
|
v
Local Training
|
v
Local Model Parameters
|
v
Weighted FedAvg
|
v
Global Model
|
v
5 Federated Rounds
|
v
Evaluation
|
v
Comparison with Centralized Random Forest

17. IMPORTANT PROJECT RESULTS

What is this used for?

These are the experimental results currently obtained from the project.

Centralized baseline

Random Forest Accuracy = 87.09%
Macro F1 = 86.94%
Weighted F1 = 87.10%

Local hospital models

Hospital 1 = 88.96%
Hospital 2 = 87.76%
Hospital 3 = 88.78%

Federated global model

Accuracy = 88.56%
Macro Precision = 89.55%
Macro Recall = 88.45%
Macro F1 = 88.56%
Weighted F1 = 88.65%

Federated rounds

Round 1 = 88.45%
Round 2 = 88.83%
Round 3 = 88.86%
Round 4 = 88.94%
Round 5 = 88.56%

18. IMPORTANT NOTE ABOUT THE FEDERATED MODEL

What is this used for?

This explains the model difference between the existing AI HealthMate
system and the Federated Learning experiment.

The existing AI HealthMate system uses:

Random Forest

The Federated Learning experiment uses:

Neural Network

The reason is that standard FedAvg is designed to aggregate model
parameters/weights, which is naturally applicable to neural networks.

The Random Forest implementation was kept unchanged as the existing
centralized baseline.

Therefore, the comparison represents an experimental comparison between
two different model architectures and training procedures.

19. IMPORTANT NOTE ABOUT PRIVACY

What is this used for?

This explains the privacy scope of the project.

The project demonstrates the Federated Learning concept where:

Hospital Data
|
v
Local Training
|
v
Model Parameters
|
v
FedAvg

Raw hospital datasets are not sent to the aggregation step during the
simulated federated training workflow.

However, the current project does NOT implement advanced privacy
mechanisms such as:

Differential Privacy
Secure Aggregation
Homomorphic Encryption
Blockchain

These are outside the current project scope.

20. QUICK COMMAND REFERENCE

Main Application

Backend

cd "C:\Users\dhiva\Desktop\AI HealthMate"
python backend/main.py

Frontend

cd "C:\Users\dhiva\Desktop\AI HealthMate\frontend"
npm run dev

Federated Learning

Create hospital datasets

python federated_learning/create_hospital_datasets.py

Prepare data

python federated_learning/prepare_hospital_data.py

Test model

python federated_learning/models/local_model.py

Train local models

python federated_learning/train_local.py

FedAvg

python federated_learning/fedavg.py

Multi-round FL

python federated_learning/federated_training.py

Evaluate

python federated_learning/evaluate_federated.py

Confusion matrix analysis

python federated_learning/analyze_confusion_matrix.py

Model comparison

python federated_learning/compare_models.py

Plot results

python federated_learning/plot_federated_results.py

Final results

python federated_learning/create_final_results.py

21. RECOMMENDED ORDER FOR PROJECT REVIEW

If you only have a few minutes for the review:

1. Start backend
   ↓
2. Start frontend
   ↓
3. Demonstrate AI HealthMate UI
   ↓
4. Explain dataset
   ↓
5. Explain Random Forest
   ↓
6. Explain Federated Learning
   ↓
7. Explain 3 simulated hospitals
   ↓
8. Explain local training
   ↓
9. Explain FedAvg
   ↓
10. Show federated results
    ↓
11. Explain limitations
    ↓
12. Explain future improvements

13. ONE-LINE PROJECT EXECUTION EXPLANATION

For your review:

"The main AI HealthMate application is executed using a FastAPI
backend and Next.js frontend. The Federated Learning experiment is
executed separately by partitioning the dataset into three simulated
hospital clients, training local neural networks, aggregating their
parameters using weighted FedAvg over five rounds, and evaluating the
resulting global model."
