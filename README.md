# Karnataka-Rainfall-Estimator
Karnataka Rainfall: ML Models, Comparison and Streamlit Demo

Phase 2 of the Statistical Modeling AAT (24AM5PCSML), BMS College of Engineering. Project: Climate Zone Identification and Rainfall Prediction in Karnataka.

This repository holds Member 3's part of Phase 2: tuned machine learning models (Random Forest, Gradient Boosting, KNN), a master comparison against the team's linear and regularized models, final model selection, real-world interpretation, and an interactive Streamlit app.

Problem

Predict the district-average daily rainfall (mm) in Karnataka from information known before the day starts: yesterday's rainfall, the 7-day average, the district's usual rainfall and the month.

Target: log(rainfall) (rainfall is strongly right-skewed); results are converted back to mm.
Data: district-level daily rainfall, 2021 to 2025 (prepared by Member 1).
Split: chronological. Train 2021-2024 (13,906 rows, 31 districts), test 2025 (5,364 rows).
Cross-validation: 5-fold GroupKFold by district, so every district is held out once (tests generalisation to unseen districts).
