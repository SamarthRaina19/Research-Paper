# Research-Paper
📰 Fake News Detection using Machine Learning & DistilBERT

This project implements a robust pipeline for detecting fake news by comparing traditional Machine Learning models (Logistic Regression, SVM) with state-of-the-art Deep Learning (DistilBERT). It also includes cross-domain evaluation using real-time news data fetched via API.

🚀 Features
Data Preprocessing
Text cleaning
Stopword removal
TF-IDF vectorization
Classical Machine Learning
Logistic Regression
Linear SVM
Deep Learning
Fine-tuned DistilBERT (Hugging Face Transformers)
Sequence classification
Real-time Validation
Tested on live news (Ukraine war, regional conflicts)
Data fetched via NewsAPI
Visualizations
Confusion matrices
Cross-domain prediction distribution charts
📊 Performance Summary

The models were trained on a balanced dataset of real and fake news:

Model	Accuracy
Logistic Regression	~98.6%
Linear SVM	~99.4%
DistilBERT (Fine-tuned)	~99.8%
🛠️ Tech Stack
Language: Python
Libraries: pandas, scikit-learn, nltk, matplotlib, seaborn
Deep Learning: torch, transformers, datasets, accelerate
API: NewsAPI
📁 Project Structure
Fake_News_Detection.ipynb      # Main notebook (EDA, training, evaluation)
distilbert_confusion_matrix.png  # Confusion matrix for DistilBERT
cross_domain_distribution.png    # Cross-domain evaluation results
⚙️ Installation & Usage
1. Clone the Repository
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
2. Install Dependencies
pip install nltk scikit-learn transformers datasets accelerate requests
3. Run the Notebook
Open Fake_News_Detection.ipynb in:
Jupyter Notebook / Jupyter Lab
OR Google Colab
Enable GPU runtime for faster DistilBERT training
🔍 Real-World Testing

This project goes beyond static datasets by incorporating real-time news (2025–2026).

Tested on:
Ukraine War news
India–Pakistan conflict news
Observation:
Model prediction distribution shifts across domains
Highlights domain adaptation challenges in NLP
🔮 Future Scope
Implement BERT-large / RoBERTa for improved contextual understanding
Develop a Streamlit web app for real-time URL-based fake news detection
Expand dataset with:
Diverse political sources
Broader geographical coverage
⭐ Contribution

Feel free to fork, raise issues, or submit pull requests to improve the project.

📌 License

This project is open-source and available under the MIT License.
