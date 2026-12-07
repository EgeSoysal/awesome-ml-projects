# Awesome ML Projects 🚀

> **8 End-to-End Machine Learning, Deep Learning, Computer Vision & LLM Projects From Scratch** - complete with core math, intuition, step-by-step build guides, annotated code, datasets, and clickable visual learning resources.

If you are looking for the theory and study order behind these projects, check out the companion guide: **[Awesome ML Roadmap](https://github.com/EgeSoysal/awesome-ml-roadmap)**.

---

## 🛠️ Quickstart & Environment Setup

Before running the projects locally (or in Google Colab), install the core Python libraries:

```bash
# Core ML, Data & Visualization (Projects 1 - 4)
pip install numpy pandas scikit-learn

# Deep Learning & Computer Vision (Projects 3, 5, 6)
pip install tensorflow torch opencv-python

# RAG & LLM Fine-Tuning (Projects 7 - 8)
pip install langchain langchain-community langchain-openai chromadb unsloth
```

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
Predicting a house's price from its square footage, room count, and location is a classic regression problem. Building this teaches you the universal ML loop: **data goes in -> prediction comes out -> error is measured -> model improves.**

* **Tech Stack & Why:** `scikit-learn` provides built-in benchmark datasets, fast train/test splitting, and clean linear models without boilerplate.
* **Dataset:** Built-in `California Housing` dataset (20,640 samples, 8 numerical features).

```text
Model        :  ŷ = wᵀx + b
Loss (MSE)   :  L = (1/n) · ∑(ŷᵢ - yᵢ)²
Optimization :  w ← w - η · ∇L   where   ∇L = (2/n) · Xᵀ(ŷ - y)
Metric       :  R² = 1 - (SS_res / SS_tot)
```

**How to Build (Step-by-Step):**
1. Load the feature matrix `X` (house attributes) and target vector `y` (median house value).
2. Reserve 20% of the data for testing so you evaluate on unseen houses.
3. Fit a `LinearRegression` model to learn optimal weights `w` and bias `b`.
4. Predict on the test set and compute Mean Absolute Error (MAE) in dollars.

```python
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# 1. Load dataset (X = features, y = house prices in $100k units)
X, y = fetch_california_housing(return_X_y=True)

# 2. Split into 80% training and 20% unseen test data
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the linear model to find optimal weights
model = LinearRegression().fit(X_tr, y_tr)

# 4. Evaluate average prediction error on unseen houses
predictions = model.predict(X_te)
print("MAE ($100k):", round(mean_absolute_error(y_te, predictions), 4))
```

* **Next Step:** Swap `LinearRegression()` with `RandomForestRegressor()` or `GradientBoostingRegressor()` to capture non-linear location effects and cut your MAE significantly.

**Learning Resource (Click preview to open):**  
[![Kaggle: Intro to Machine Learning](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Flearn%2Fintro-to-machine-learning?w=600&h=315)](https://www.kaggle.com/learn/intro-to-machine-learning)

---

## 2. Spam Detector

**Core Idea & Use Cases:**  
Teaching a model to read raw text and classify it as spam or legitimate (`ham`) is your first step into Natural Language Processing (NLP). The exact same pipeline powers support ticket routing, toxic comment moderation, and sentiment analysis.

* **Tech Stack & Why:** `pandas` handles CSV loading, `TfidfVectorizer` converts raw words into weighted numerical vectors, and `MultinomialNB` computes fast word probabilities.
* **Dataset:** SMS Spam Collection (`spam.csv` from UCI / Kaggle, 5,574 labeled SMS messages).

```text
TF-IDF       :  tf-idf(t, d) = tf(t, d) · log(N / df(t))
Naive Bayes  :  ŷ = argmax_c P(c) · ∏ P(wᵢ | c)
Smoothing    :  P(w | c) = (count(w, c) + 1) / (∑ count(·, c) + |V|)
Precision    :  TP / (TP + FP)
```

**How to Build (Step-by-Step):**
1. Download `spam.csv` and split messages (`v2`) and labels (`v1`) into train and test sets.
2. Fit `TfidfVectorizer` **only** on training text (to avoid data leakage) while stripping common English stop words.
3. Train a `MultinomialNB` classifier on the vectorized word frequencies.
4. Inspect Precision, Recall, and F1-score instead of raw Accuracy (since spam is the minority class).

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Load SMS dataset and split into train/test
df = pd.read_csv("spam.csv", encoding="latin-1")
X_tr, X_te, y_tr, y_te = train_test_split(df["v2"], df["v1"], test_size=0.2, random_state=42)

# 2. Convert text into TF-IDF numerical features
vec = TfidfVectorizer(stop_words="english")
X_tr_vec = vec.fit_transform(X_tr)
X_te_vec = vec.transform(X_te)

# 3. Train Naive Bayes classifier and evaluate Precision/Recall
model = MultinomialNB().fit(X_tr_vec, y_tr)
pred = model.predict(X_te_vec)
print(classification_report(y_te, pred))
```

* **Next Step:** Test custom messages with `model.predict(vec.transform(["Claim your free prize!"]))` and compare results against `LogisticRegression()`.

**Learning Resource (Click preview to open):**  
[![Kaggle: Intro to NLP](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Flearn-guide%2Fintro-nlp?w=600&h=315)](https://www.kaggle.com/learn-guide/intro-nlp)

---

## 3. Digit Recognizer

**Core Idea & Purpose:**  
The *"Hello World"* of Deep Learning. You build a multi-layer neural network that takes a `28 x 28` grayscale image of a handwritten digit and classifies it into `0-9`, reaching ~98% accuracy in seconds.

* **Tech Stack & Why:** `TensorFlow / Keras` lets you stack neural layers declaratively and handles automatic differentiation (backpropagation) under the hood.
* **Dataset:** Classic MNIST dataset (60,000 training images, 10,000 test images, auto-downloaded via Keras).

```text
Input        :  x ∈ ℝ⁷⁸⁴  (28x28 pixels normalized to [0, 1])
Hidden Layer :  h = ReLU(W₁x + b₁)   where   ReLU(z) = max(0, z)
Output Layer :  softmax(z)ᵢ = exp(zᵢ) / ∑ exp(zⱼ)
Loss         :  L = -∑ yᵢ · log(ŷᵢ)   (+ Dropout 0.2)
```

**How to Build (Step-by-Step):**
1. Load MNIST arrays and divide pixel values (`0-255`) by `255.0` so gradients train smoothly.
2. Flatten the `28 x 28` grid into a 784-element vector and pass it through a 128-neuron `ReLU` layer.
3. Add `Dropout(0.2)` to randomly disable 20% of neurons per step, forcing the network to generalize rather than memorize.
4. Compile with the `Adam` optimizer, train for 5 epochs, and evaluate on the 10,000 test digits.

```python
import tensorflow as tf

# 1. Load and normalize pixel values from [0, 255] to [0, 1]
mnist = tf.keras.datasets.mnist
(x_tr, y_tr), (x_te, y_te) = mnist.load_data()
x_tr, x_te = x_tr / 255.0, x_te / 255.0

# 2. Define neural network architecture
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),   # 28x28 -> 784
    tf.keras.layers.Dense(128, activation="relu"),   # Hidden layer
    tf.keras.layers.Dropout(0.2),                    # Regularization
    tf.keras.layers.Dense(10)                        # 10 digit logits
])

# 3. Compile, train for 5 epochs, and test accuracy
loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
model.fit(x_tr, y_tr, epochs=5)
model.evaluate(x_te, y_te)
```

* **Next Step:** Replace `Flatten + Dense` with `Conv2D` and `MaxPooling2D` layers to push accuracy past 99.2%.

**Learning Resource (Click preview to open):**  
[![TensorFlow: Beginner Quickstart](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.tensorflow.org%2Ftutorials%2Fquickstart%2Fbeginner?w=600&h=315)](https://www.tensorflow.org/tutorials/quickstart/beginner)

---

## 4. Movie Recommender

**Core Idea & Purpose:**  
Build a content-based *"Because you watched..."* recommendation engine without needing a neural network training loop.

* **Tech Stack & Why:** `CountVectorizer` builds a bag-of-words matrix from movie metadata, and `cosine_similarity` measures geometric closeness across thousands of films in milliseconds.
* **Dataset:** TMDB 5000 Movie Dataset (preprocessed `tmdb_tags.csv` containing `title` and combined `tags`).

```text
Vectorize    :  vₘ = count(word, tagsₘ)
Similarity   :  cos(θ) = (A · B) / (||A|| · ||B||)
Recommend    :  rec(m) = top_k sim(m, ·)
```

**How to Build (Step-by-Step):**
1. Combine each movie's genres, keywords, cast, director, and plot overview into a single `tags` column.
2. Vectorize the top 5,000 most frequent words across all movies.
3. Compute the pairwise `N x N` cosine similarity matrix.
4. Given any movie title, sort all other movies by similarity score and return the top `k` matches.

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load preprocessed movie titles and combined metadata tags
movies = pd.read_csv("tmdb_tags.csv")  # columns: title, tags

# 2. Convert tag strings into 5,000-dimensional word count vectors
cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(movies["tags"])

# 3. Compute pairwise cosine similarity between all movies
sim = cosine_similarity(vectors)

# 4. Return top-k most similar movies for a given title
def recommend(title, k=5):
    i = movies.index[movies["title"] == title][0]
    ranked = sorted(enumerate(sim[i]), key=lambda x: -x[1])
    return [movies.title[j] for j, _ in ranked[1:k + 1]]

print(recommend("Inception"))
```

* **Next Step:** Apply Porter Stemming (`nltk`) before vectorizing so words like *"action"* and *"actions"* map to the same root token.

**Learning Resource (Click preview to open):**  
[![freeCodeCamp: Movie Recommendation System](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.freecodecamp.org%2Fnews%2Fbuild-a-movie-recommendation-system-with-python%2F?w=600&h=315)](https://www.freecodecamp.org/news/build-a-movie-recommendation-system-with-python/)

---

## 5. Cat vs Dog Classifier

**Core Idea & Transfer Learning:**  
Instead of training a vision model from scratch on millions of images, take a pretrained backbone (`MobileNetV2`), freeze its learned visual features, and train a lightweight classification head on top.

* **Tech Stack & Why:** `MobileNetV2` (pretrained on ImageNet) already detects edges, fur, ears, and eyes, letting you reach >95% accuracy on a small dataset in minutes.
* **Dataset:** Cats vs Dogs dataset (loaded via TensorFlow Datasets / `image_dataset_from_directory`).

```text
Backbone     :  φ = MobileNetV2 (frozen),  φ(x) ∈ ℝ¹²⁸⁰
Prediction   :  ŷ = σ(wᵀφ(x) + b)
Loss (BCE)   :  L = -[y · log(ŷ) + (1 - y) · log(1 - ŷ)]
Fine-Tuning  :  Unfreeze top layers with η_fine-tune ≪ η
```

**How to Build (Step-by-Step):**
1. Load `MobileNetV2` without its original 1,000-class head (`include_top=False`) and set `base.trainable = False`.
2. Add a `Rescaling` layer to map pixel values from `[0, 255]` into `[-1, 1]` (expected by MobileNetV2).
3. Pool the spatial feature maps with `GlobalAveragePooling2D()` and attach a single binary output neuron `Dense(1)`.
4. Train the new head first, then optionally unfreeze the top layers for fine-tuning with a tiny learning rate (`1e-5`).

```python
import tensorflow as tf

# 1. Load pretrained MobileNetV2 without classification head and freeze it
base = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3), include_top=False, weights="imagenet"
)
base.trainable = False

# 2. Stack rescaling, frozen backbone, pooling, and binary classifier head
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1)
])

# 3. Compile with Binary Cross-Entropy loss and train on image batches
model.compile(
    optimizer="adam",
    metrics=["accuracy"],
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True)
)
# model.fit(train_ds, validation_data=val_ds, epochs=10)
```

* **Next Step:** Add `RandomFlip` and `RandomRotation` data augmentation layers before `Rescaling` to eliminate overfitting.

**Learning Resource (Click preview to open):**  
[![TensorFlow: Transfer Learning](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.tensorflow.org%2Ftutorials%2Fimages%2Ftransfer_learning?w=600&h=315)](https://www.tensorflow.org/tutorials/images/transfer_learning)

---

## 6. Real-Time Emotion Detector

**Core Idea & Computer Vision:**  
Train a Convolutional Neural Network (CNN) on `48 x 48` grayscale facial images across 7 emotions (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`), then hook it up to a live webcam stream via OpenCV.

* **Tech Stack & Why:** `PyTorch` builds the custom CNN feature extractor, while `OpenCV` captures live webcam frames and crops faces in real time using Haar Cascades.
* **Dataset:** FER-2013 Facial Expression Recognition dataset (Kaggle, 35,887 labeled grayscale face images).

```text
Convolution  :  (I * K)(x, y) = ∑ᵢ ∑ⱼ I(x + i, y + j) · K(i, j)
Loss         :  L = -∑ yₖ · log(ŷₖ)
Insight      :  High accuracy on 'happy' (~89%); 'fear' and 'sad' often overlap
```

**How to Build (Step-by-Step):**
1. Train a PyTorch CNN (`Conv2d -> ReLU -> MaxPool2d`) on FER-2013 and save the trained weights (`emotion_cnn.pth`).
2. Open your webcam stream with `cv2.VideoCapture(0)` and convert each frame to grayscale.
3. Detect face bounding boxes `(x, y, w, h)` using OpenCV's `CascadeClassifier`.
4. Crop and resize each detected face to `48 x 48`, feed it into your CNN, and draw the predicted emotion label on screen.

```python
import cv2
import torch.nn as nn

# 1. Core CNN feature extraction block (PyTorch)
conv_block = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3),
    nn.ReLU(),
    nn.MaxPool2d(2)
)

# 2. Initialize webcam and OpenCV face detector
cap = cv2.VideoCapture(0)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# 3. Read frame, detect faces, and resize to 48x48 for CNN inference
ok, frame = cap.read()
if ok:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        face_roi = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
        # Pass normalized face_roi tensor to your trained CNN model here
```

* **Next Step:** Plot a Confusion Matrix on the FER-2013 test split to analyze why the model confuses `fear` and `sad`.

**Dataset & Tutorial (Click previews to open):**

| Dataset (Kaggle FER-2013) | OpenCV Face Detection Guide |
| :---: | :---: |
| [![FER-2013 Dataset](https://s0.wp.com/mshots/v1/https%3A%2F%2Fwww.kaggle.com%2Fdatasets%2Fmsambare%2Ffer2013?w=450&h=240)](https://www.kaggle.com/datasets/msambare/fer2013) | [![OpenCV Cascade Classifier](https://s0.wp.com/mshots/v1/https%3A%2F%2Fdocs.opencv.org%2F4.x%2Fdb%2Fd28%2Ftutorial_cascade_classifier.html?w=450&h=240)](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) |

---

## 7. Chat with Your Own Notes - RAG

**Core Idea & Purpose:**  
Retrieval-Augmented Generation (RAG) lets an LLM answer questions accurately over your private PDFs and study notes without retraining the model.

* **Tech Stack & Why:** `LangChain` orchestrates document splitting and prompting, `OpenAIEmbeddings` (or local HuggingFace embeddings) maps text to dense vectors, and `Chroma` stores and searches them locally.
* **Dataset:** Your own PDF lecture notes, Markdown files, or technical documentation.

```text
Embedding    :  e = Embed(chunk) ∈ ℝ¹⁵³⁶
Retrieval    :  sim(q, d) = (q · d) / (||q|| · ||d||),   top_k = argmax_d cos(q, d)
Attention    :  Attention(Q, K, V) = softmax((Q · Kᵀ) / √d_k) · V
```

**How to Build (Step-by-Step):**
1. Load your PDFs/notes and split them into overlapping chunks (e.g., 500 characters with 50-character overlap) so context isn't cut mid-sentence.
2. Convert every chunk into an embedding vector and persist it inside a local `Chroma` vector database.
3. At query time, embed the user's question and retrieve the `top-k` most semantically similar chunks.
4. Inject those retrieved chunks into the LLM prompt as grounded context and instruct the model to answer strictly from those sources.

```python
# 1. Split loaded documents into overlapping text chunks
chunks = splitter.split_documents(docs)
emb = OpenAIEmbeddings()

# 2. Index chunks in ChromaDB and expose a similarity retriever
db = Chroma.from_documents(chunks, emb)
retriever = db.as_retriever(search_kwargs={"k": 4})

# 3. Retrieve relevant context and generate a grounded answer
relevant_docs = retriever.invoke(question)
prompt = f"Answer using only the context below:\n{relevant_docs}\n\nQuestion: {question}"
answer = llm.invoke(prompt)
print(answer.content)
```

* **Next Step:** Add source citations (filename + page number) to the output and wrap the pipeline in a simple `Streamlit` or `Gradio` chat UI.

**Learning Resources (Click previews to open):**

| YouTube Tutorial (freeCodeCamp) | GitHub Notebooks (LangChain) |
| :---: | :---: |
| [![Learn RAG From Scratch](https://img.youtube.com/vi/sVcwVQRHIc8/maxresdefault.jpg)](https://www.youtube.com/watch?v=sVcwVQRHIc8) | [![rag-from-scratch](https://opengraph.githubassets.com/1/langchain-ai/rag-from-scratch)](https://github.com/langchain-ai/rag-from-scratch) |

---

## 8. Fine-Tune Your Own LLM

**Core Idea & LoRA (Low-Rank Adaptation):**  
Adapt an open-weights LLM (e.g., Qwen or Gemma) to follow a specific style or domain skill on a free Google Colab T4 GPU by freezing the base weights (`W₀`) and training two tiny low-rank adapter matrices (`A` and `B`).

* **Tech Stack & Why:** `Unsloth` optimizes LoRA attention kernels to run 2x faster with 60% less VRAM, making 7B-parameter fine-tuning possible on free Colab GPUs.
* **Dataset:** A JSONL/HuggingFace dataset of 200-1,000 instruction/response pairs formatted in your target style.

```text
LoRA Update  :  W = W₀ + ΔW = W₀ + B·A   (B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), r ≪ d)
Forward Pass :  h = W₀x + (α / r) · BAx
Loss         :  L = -∑ log P(xₜ | x_<t)
```

**How to Build (Step-by-Step):**
1. Load a 4-bit quantized base model (`Qwen2.5-7B` or `Gemma`) via `FastLanguageModel.from_pretrained`.
2. Attach trainable LoRA adapters (`r=16`) to the attention and MLP projection layers—updating <1% of total parameters.
3. Run supervised fine-tuning (`SFTTrainer`) on your instruction dataset while monitoring training loss.
4. Save the lightweight LoRA adapter weights (or export directly to `GGUF` to run locally via Ollama).

```python
from unsloth import FastLanguageModel

# 1. Load 4-bit quantized base model on a free Colab GPU
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B",
    max_seq_length=2048,
    load_in_4bit=True,
)

# 2. Attach low-rank LoRA adapters (trains <1% of parameters)
model = FastLanguageModel.get_peft_model(model, r=16)

# 3. Train with SFTTrainer on your custom instruction dataset
# trainer = SFTTrainer(model=model, train_dataset=dataset, ...)
# trainer.train()

# 4. Save the trained LoRA adapter weights
model.save_pretrained("lora_model")
```

* **Next Step:** Compare the base model's answers against your fine-tuned LoRA model on 10 unseen prompts to verify style and accuracy improvements.

**Learning Resource (Click preview to open):**  
[![Unsloth AI GitHub](https://opengraph.githubassets.com/1/unslothai/unsloth)](https://github.com/unslothai/unsloth)

---

## 🤝 Contributing & License

Contributions, notebook improvements, and bug fixes are welcome! Released under the **MIT License**.
