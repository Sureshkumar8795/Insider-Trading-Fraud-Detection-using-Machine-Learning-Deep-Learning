# Insider-Trading-Fraud-Detection-using-Machine-Learning-Deep-Learning
This project focuses on detecting fraudulent insider trading activities using a combination of machine learning and deep learning techniques. It analyzes financial transaction data and classifies whether a transaction is genuine or fraudulent.

🚀 Overview
This project focuses on detecting fraudulent insider trading activities using machine learning and deep learning techniques.
It processes financial transaction data, applies preprocessing, dimensionality reduction, clustering, and deep learning models to classify transactions as Genuine or Fraud.

The project includes both:
🖥️ Streamlit Web App (Main.py)
💻 Console-based ML Script (MainFile.py)
🎯 Features
📂 Upload and analyze CSV dataset
🧹 Data preprocessing & missing value handling
🔢 Label Encoding for categorical features
📉 PCA (Principal Component Analysis) for dimensionality reduction
🤖 Autoencoder model for feature learning
📊 K-Means clustering for fraud detection
🧠 1D CNN model for classification
📈 Performance metrics (Accuracy, Precision, Recall, F1 Score)
🎨 Interactive UI using Streamlit
🛠️ Tech Stack
Python 🐍
Pandas & NumPy
Scikit-learn
TensorFlow / Keras
Matplotlib
Streamlit

📂 Project Structure
project/
│── Main.py              # Streamlit Web App
│── MainFile.py          # Console Version
│── insiderdata.csv      # Dataset
│── 1.jpg                # Background Image
│── README.md            # Documentation
📊 Dataset Details

The dataset contains insider trading transaction details such as:

Transaction Date
Buy/Sell
Acceptance Date Time
Issuer Name
Trading Symbol
Reporting Owner
Sector
Market Cap
Share Details
Total Value
Label (Fraud / Genuine)
⚙️ Installation
# Clone repository
https://github.com/Sureshkumar8795/Insider-Trading-Fraud-Detection-using-Machine-Learning-Deep-Learning.git

cd your-repo-name

# Install dependencies
pip install pandas numpy scikit-learn matplotlib tensorflow streamlit pillow
▶️ How to Run
🔹 Run Streamlit App
streamlit run Main.py
🔹 Run Console Version
python MainFile.py
🔍 Workflow
1. Data Upload / Selection
User uploads CSV file (Streamlit UI) or selects file manually
2. Data Preprocessing
Missing value detection
Label Encoding of categorical columns
3. Feature Engineering
PCA reduces feature dimensions
4. Model Implementation
Autoencoder (feature compression)
K-Means clustering (unsupervised detection)
CNN model (supervised classification)
5. Evaluation
Accuracy
Precision
Sensitivity (Recall)
F1 Score
📈 Output
Displays processed dataset
Visualizes clustering results
Shows CNN model performance

Predicts:
✅ Genuine Transactions
⚠️ Fraud Transactions
⚠️ Notes
Ensure dataset contains a Label column
Column names must match the expected format
Large datasets may take longer to train CNN
🔮 Future Improvements
Add more ML models (Random Forest, XGBoost)
Improve accuracy with hyperparameter tuning
Deploy as a full web application
Add real-time fraud detection
👤 Author

Sureshkumar
