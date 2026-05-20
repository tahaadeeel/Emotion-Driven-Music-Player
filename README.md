Markdown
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
2. Create a virtual environment (Recommended)

Bash
python -m venv venv
source venv/bin/activate  # On Windows use: .\venv\Scripts\activate
3. Install dependencies

Bash
pip install -r requirements.txt
4. Configure Environment Variables (.env)
To run this project on your local machine, you must generate your own API keys.

Go to the Spotify Developer Dashboard and create an app to get your Client ID and Client Secret. Ensure your Redirect URI is set to http://localhost:8888/callback.

Go to the Genius API Clients page to generate an Access Token.

Create a new file in the root directory named exactly .env and paste your keys inside:

Plaintext
SPOTIPY_CLIENT_ID="your_spotify_id"
SPOTIPY_CLIENT_SECRET="your_spotify_secret"
SPOTIPY_REDIRECT_URI="http://localhost:8888/callback"
GENIUS_ACCESS_TOKEN="your_genius_token"
🚀 Usage
Step 1: Authenticate Spotify
Before running the main application, you must authenticate your Spotify account to grant playback access. Run the authorization script:

Bash
python auth.py
(This will open a browser window asking you to log into Spotify. Once authorized, it will create a secure .cache file in your directory).

Step 2: Run the Custom Mood DJ

Bash
python custom_mood_dj.py
Click "1. Scan Full Library" to allow the NLP model to process your tracks.

Step into the webcam frame and let the XGBoost model detect your current mood.

Click "2. Match Mood & Play" to trigger music playback based on your expression.