# Awesome ML Projects 🚀

> **8 End-to-End Machine Learning, Deep Learning, Computer Vision & LLM Projects From Scratch** - complete with core math, intuition, working code, datasets, and clickable visual learning resources.

If you are looking for the theory and study order behind these projects, check out the companion guide: **[Awesome ML Roadmap](https://github.com/EgeSoysal/awesome-ml-roadmap)**.

---

## 📋 Table of Contents

1. [House Price Predictor (Regression)](#1-house-price-predictor)
2. [Spam Detector (NLP & Naive Bayes)](#2-spam-detector)
3. [Digit Recognizer (Neural Networks)](#3-digit-recognizer)
4. [Movie Recommender (Vector Space & Cosine Similarity)](#4-movie-recommender)
5. [Cat vs Dog Classifier (Transfer Learning)](#5-cat-vs-dog-classifier)
6. [Real-Time Emotion Detector (CNN & OpenCV)](#6-real-time-emotion-detector)
7. [Chat with Your Own Notes (RAG Architecture)](#7-chat-with-your-own-notes-rag)
8. [Fine-Tune Your Own LLM (LoRA & Unsloth)](#8-fine-tune-your-own-llm)

---

## 1. House Price Predictor

**Core Idea & Loop:**  
Predicting a house's price from its square footage, room count, and location is a classic regression problem. It is the most fundamental task an ML model can perform: predicting a continuous number. Building this teaches you the universal ML loop: **data goes in -> prediction comes out -> error is measured -> model improves.**

```text
Model        :  ŷ = wᵀx + b
Loss (MSE)   :  L = (1/n) · ∑(ŷᵢ - yᵢ)²
Optimization :  w ← w - η · ∇L   where   ∇L = (2/n) · Xᵀ(ŷ - y)
Metric       :  R² = 1 - (SS_res / SS_tot)
```

```python
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_tr, y_tr)
print("MAE:", mean_absolute_error(y_te, model.predict(X_te)))
```

* **Dataset:** Built-in `California Housing` dataset via `scikit-learn`.

**Learning Resource (Click preview to open):**  
[![Kaggle: Intro to Machine Learning](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Flearn%2Fintro-to-machine-learning?w=600&h=315)](https://www.kaggle.com/learn/intro-to-machine-learning)

---

## 2. Spam Detector

**Core Idea & Use Cases:**  
Teaching a model to read text and classify it as spam or ham is your first step into Natural Language Processing (NLP). The exact same pipeline powers support ticket routing, toxic comment moderation, and sentiment analysis.

```text
TF-IDF       :  tf-idf(t, d) = tf(t, d) · log(N / df(t))
Naive Bayes  :  ŷ = argmax_c P(c) · ∏ P(wᵢ | c)
Smoothing    :  P(w | c) = (count(w, c) + 1) / (∑ count(·, c) + |V|)
Precision    :  TP / (TP + FP)
```

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

df = pd.read_csv("spam.csv", encoding="latin-1")
X_tr, X_te, y_tr, y_te = train_test_split(df["v2"], df["v1"], test_size=0.2, random_state=42)

vec = TfidfVectorizer(stop_words="english")
model = MultinomialNB().fit(vec.fit_transform(X_tr), y_tr)
pred = model.predict(vec.transform(X_te))
print(classification_report(y_te, pred))
```

* **Dataset:** SMS Spam Collection (UCI / Kaggle).

**Learning Resource (Click preview to open):**  
[![Kaggle: Intro to NLP](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Flearn-guide%2Fintro-nlp?w=600&h=315)](https://www.kaggle.com/learn-guide/intro-nlp)

---

## 3. Digit Recognizer

**Core Idea & Purpose:**  
The *"Hello World"* of Deep Learning. You build a neural network that takes a `28 x 28` grayscale image of a handwritten digit and classifies it into `0-9`, easily reaching ~98% accuracy.

```text
Input        :  x ∈ ℝ⁷⁸⁴  (28x28 pixels normalized to [0, 1])
Hidden Layer :  h = ReLU(W₁x + b₁)   where   ReLU(z) = max(0, z)
Output Layer :  softmax(z)ᵢ = exp(zᵢ) / ∑ exp(zⱼ)
Loss         :  L = -∑ yᵢ · log(ŷᵢ)   (+ Dropout 0.2)
```

```python
import tensorflow as tf

mnist = tf.keras.datasets.mnist
(x_tr, y_tr), (x_te, y_te) = mnist.load_data()
x_tr, x_te = x_tr / 255.0, x_te / 255.0

model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10)
])

loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
model.fit(x_tr, y_tr, epochs=5)
model.evaluate(x_te, y_te)
```

* **Dataset:** Classic MNIST dataset via `tf.keras.datasets`.

**Learning Resource (Click preview to open):**  
[![TensorFlow: Beginner Quickstart](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.tensorflow.org%2Ftutorials%2Fquickstart%2Fbeginner?w=600&h=315)](https://www.tensorflow.org/tutorials/quickstart/beginner)

---

## 4. Movie Recommender

**Core Idea & Purpose:**  
Build a content-based *"Because you watched..."* recommendation engine without needing a neural network training loop.

```text
Vectorize    :  vₘ = count(word, tagsₘ)
Similarity   :  cos(θ) = (A · B) / (||A|| · ||B||)
Recommend    :  rec(m) = top_k sim(m, ·)
```

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("tmdb_tags.csv")  # columns: title, tags
cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(movies["tags"])
sim = cosine_similarity(vectors)

def recommend(title, k=5):
    i = movies.index[movies["title"] == title][0]
    ranked = sorted(enumerate(sim[i]), key=lambda x: -x[1])
    return [movies.title[j] for j, _ in ranked[1:k + 1]]
```

* **Dataset:** TMDB 5000 Movie Dataset (Kaggle).

**Learning Resource (Click preview to open):**  
[![freeCodeCamp: Movie Recommendation System](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.freecodecamp.org%2Fnews%2Fbuild-a-movie-recommendation-system-with-python%2F?w=600&h=315)](https://www.freecodecamp.org/news/build-a-movie-recommendation-system-with-python/)

---

## 5. Cat vs Dog Classifier

**Core Idea & Transfer Learning:**  
Instead of training a vision model from scratch on millions of images, take a pretrained backbone (`MobileNetV2`), freeze its learned visual features, and train a lightweight classification head on top.

```text
Backbone     :  φ = MobileNetV2 (frozen),  φ(x) ∈ ℝ¹²⁸⁰
Prediction   :  ŷ = σ(wᵀφ(x) + b)
Loss (BCE)   :  L = -[y · log(ŷ) + (1 - y) · log(1 - ŷ)]
Fine-Tuning  :  Unfreeze top layers with η_fine-tune ≪ η
```

```python
import tensorflow as tf

base = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3), include_top=False, weights="imagenet"
)
base.trainable = False  # Freeze pretrained weights

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer="adam",
    metrics=["accuracy"],
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True)
)
# model.fit(train_ds, validation_data=val_ds, epochs=10)
```

* **Dataset:** Cats vs Dogs dataset (TensorFlow Datasets).

**Learning Resource (Click preview to open):**  
[![TensorFlow: Transfer Learning](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.tensorflow.org%2Ftutorials%2Fimages%2Ftransfer_learning?w=600&h=315)](https://www.tensorflow.org/tutorials/images/transfer_learning)

---

## 6. Real-Time Emotion Detector

**Core Idea & Computer Vision:**  
Train a Convolutional Neural Network (CNN) on `48 x 48` grayscale facial images across 7 emotions (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`), then hook it up to a live webcam stream via OpenCV.

```text
Convolution  :  (I * K)(x, y) = ∑ᵢ ∑ⱼ I(x + i, y + j) · K(i, j)
Loss         :  L = -∑ yₖ · log(ŷₖ)
Insight      :  High accuracy on 'happy' (~89%); 'fear' and 'sad' often overlap
```

```python
import cv2
import torch.nn as nn

# Core CNN building blocks (PyTorch)
conv_block = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2)
)

# Real-time webcam inference loop (OpenCV)
cap = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

ok, frame = cap.read()
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
faces = detector.detectMultiScale(gray, 1.3, 5)
for (x, y, w, h) in faces:
    face = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
```

**Dataset & Tutorial (Click previews to open):**

| Dataset (Kaggle FER-2013) | OpenCV Face Detection Guide |
| :---: | :---: |
| [![FER-2013 Dataset](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fmsambare%2Ffer2013?w=450&h=240)](https://www.kaggle.com/datasets/msambare/fer2013) | [![OpenCV Cascade Classifier](https://s0.wp.com/mshots/v1/https%3A%2F%2Fdocs.opencv.org%2F4.x%2Fdb%2Fd28%2Ftutorial_cascade_classifier.html?w=450&h=240)](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) |

---

## 7. Chat with Your Own Notes - RAG

**Core Idea & Purpose:**  
Retrieval-Augmented Generation (RAG) lets an LLM answer questions accurately over your private PDFs and study notes without retraining the model.

```text
Embedding    :  e = Embed(chunk) ∈ ℝ¹⁵³⁶
Retrieval    :  sim(q, d) = (q · d) / (||q|| · ||d||),   top_k = argmax_d cos(q, d)
Attention    :  Attention(Q, K, V) = softmax((Q · Kᵀ) / √d_k) · V
```

```python
# 1. Chunk documents and generate embeddings
chunks = splitter.split_documents(docs)
emb = OpenAIEmbeddings()

# 2. Store in vector database & create retriever
db = Chroma.from_documents(chunks, emb)
retriever = db.as_retriever()

# 3. Retrieve relevant context and query LLM
relevant_docs = retriever.invoke(question)
prompt = f"Context: {relevant_docs}\nQuestion: {question}"
answer = llm.invoke(prompt)
```

**Learning Resources (Click previews to open):**

| YouTube Tutorial (freeCodeCamp) | GitHub Notebooks (LangChain) |
| :---: | :---: |
| [![Learn RAG From Scratch](https://img.youtube.com/vi/sVcwVQRHIc8/maxresdefault.jpg)](https://www.youtube.com/watch?v=sVcwVQRHIc8) | [![rag-from-scratch](https://opengraph.githubassets.com/1/langchain-ai/rag-from-scratch)](https://github.com/langchain-ai/rag-from-scratch) |

---

## 8. Fine-Tune Your Own LLM

**Core Idea & LoRA (Low-Rank Adaptation):**  
Adapt an open-weights LLM (e.g., Qwen or Gemma) to follow a specific style or domain skill on a free Google Colab GPU by freezing the base weights (`W₀`) and training two tiny low-rank matrices (`A` and `B`).

```text
LoRA Update  :  W = W₀ + ΔW = W₀ + B·A   (B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), r ≪ d)
Forward Pass :  h = W₀x + (α / r) · BAx
Loss         :  L = -∑ log P(xₜ | x_<t)
```

```python
from unsloth import FastLanguageModel

# 1. Load model and attach LoRA adapters
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B",
    max_seq_length=2048,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(model, r=16)

# 2. Train with SFTTrainer on your custom dataset
# trainer = SFTTrainer(model=model, train_dataset=dataset, ...)
# trainer.train()

# 3. Save LoRA adapters
model.save_pretrained("lora_model")
```

**Learning Resource (Click preview to open):**  
[![Unsloth AI GitHub](https://opengraph.githubassets.com/1/unslothai/unsloth)](https://github.com/unslothai/unsloth)

---

## 🤝 Contributing & License

Contributions, notebook improvements, and bug fixes are welcome! Released under the **MIT License**.
