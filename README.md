# Intrusion Detection System (IDS) - AI Sentinel 🛡️

## Project Overview

*   **The system will detect whether network traffic is normal or malicious.**
*   **It will identify common attacks such as DoS and Brute Force using the CICIDS2017 dataset.**
*   **The machine learning model will achieve good accuracy (around 85–95%) in detecting attacks.**
*   **The system will display clear results showing attack type and detection status.**
*   **The project will demonstrate how Machine Learning improves cybersecurity by automatically detecting network threats.**

## Getting Started

1.  Ensure you have downloaded the CICIDS2017 dataset and placed it in the `dataset/` directory as `cicids2017.csv`.
2.  Install requirements: `pip install -r requirements.txt`
3.  Train the model: `python model.py`
4.  Start the web dashboard: `python app.py`
5.  Access the web app at `http://127.0.0.1:5005`
