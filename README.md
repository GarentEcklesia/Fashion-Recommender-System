# 👗 Fashion Recommender System

An intelligent, content-based recommendation engine designed for Indonesian e-commerce fashion products. This project utilizes Natural Language Processing (NLP) with **IndoBERT** embeddings to understand product semantics and provides personalized recommendations through a hybrid filtering approach.

## 🚀 Live Demo

Discover your perfect style with our interactive web app:

[**➡️ Click here to launch the Streamlit App**](https://fashion-recommender-system-garent-ecklesia.streamlit.app/)

## 💡 Features

* **Hybrid Recommendation Engine:** Combines **Semantic Similarity** (using BERT embeddings), **Category Matching**, and **Price Proximity** to deliver the most relevant results.
* **Advanced NLP:** Utilizes the `indobenchmark/indobert-base-p1` model to generate high-quality 768-dimensional vector embeddings for Indonesian product descriptions.
* **Smart Diversity:** Implements a re-ranking algorithm to ensure recommendations cover a variety of product types, preventing monotony in results.
* **Interactive Analytics:** Features dynamic visualizations using **Plotly** to compare prices and visualize similarity scores between the selected item and recommendations.
* **Robust Filtering:** Allows users to filter the dataset by specific categories and price ranges in real-time.

## ⚙️ Tech Stack

* **Data Manipulation:** Pandas, NumPy
* **Natural Language Processing:** Hugging Face Transformers, PyTorch
* **Model:** IndoBERT (indobenchmark/indobert-base-p1)
* **Similarity Metric:** Scikit-learn (Cosine Similarity)
* **Visualization:** Plotly Express, Plotly Graph Objects
* **Web Framework:** Streamlit
* **Deployment:** Streamlit Cloud

## 🧠 Model & Data Details

* **Architecture:** **IndoBERT** (BERT pre-trained on Indonesian corpus). The system converts text descriptions into dense vectors and calculates the **Cosine Similarity** between products.
* **Dataset:** [Indonesian E-commerce Product Dataset (Kaggle)](https://www.kaggle.com/datasets/safrizalardanaa/produk-ecommerce-indonesia) containing thousands of fashion items from various local shops.
* **Methodology:**
    1.  **Preprocessing:** Cleaning text, removing stopwords, and normalizing prices.
    2.  **Embedding:** Generating 768-d vectors for every product description.
    3.  **Hybrid Scoring:** `Final Score = (0.6 * Semantic) + (0.25 * Category) + (0.15 * Price)`.
    4.  **Diversity Penalty:** penalizes repetitive categories in the top N results to ensure variety.

## 🛠️ How to Run Locally

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/GarentEcklesia/Fashion-Recommender-System
    cd Fashion-Recommender-System
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

## 📬 Contact

Garent Ecklesia - [garentecklesia45678@gmail.com](mailto:garentecklesia45678@gmail.com)

## 📝 License
This project is open-source and free to use for educational and research purposes.
