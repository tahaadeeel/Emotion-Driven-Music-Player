# 🎵 Custom Mood DJ (FER2013 + ML Pipeline)

An end-to-end Machine Learning application that detects real-time facial expressions using a custom-trained vision model and dynamically curates Spotify playback based on the user's emotional state and song lyric sentiment.

## 🧠 Project Architecture

Unlike standard applications that rely on pre-packaged deep learning wrappers, this project features a fully custom-engineered machine learning pipeline:

1. **Facial Emotion Recognition (Vision):** Real-time webcam feeds are processed using OpenCV Haar Cascades for face detection. Faces are cropped, resized, and passed through a custom Histogram of Oriented Gradients (HOG) feature extractor before being classified by an **XGBoost** model (trained on the FER2013 dataset).
2. **Lyric Sentiment Analysis (NLP):** Song lyrics are fetched dynamically via the Genius API and processed through an **SGDClassifier** text model to categorize tracks into distinct emotional buckets.
3. **Playback Engine:** Spotipy bridges the ML classifications with live music control, cross-referencing the user's detected emotion with the analyzed track library.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Machine Learning:** `scikit-learn`, `xgboost`, `scikit-image`, `numpy`, `pandas`
* **Computer Vision:** `opencv-python`
* **APIs:** `spotipy` (Spotify), `lyricsgenius` (Genius)
* **UI:** `Tkinter`, `Pillow`

## ⚙️ Setup and Installation

**1. Clone the repository**
```bash
git clone [https://github.com/tahaadeeel/Emotion-Driven-Music-Player.git](https://github.com/tahaadeeel/Emotion-Driven-Music-Player.git)
cd Emotion-Driven-Music-Player