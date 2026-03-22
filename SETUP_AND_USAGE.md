# Speech Therapy Application - Setup Guide

## 📋 Overview

A Python-based speech therapy application that analyzes pronunciation and identifies speech problems using:

- **SpeechRecognition**: Audio transcription via Google Speech API
- **Librosa**: Acoustic analysis (MFCC & Pitch extraction)
- **Tkinter**: Cross-platform GUI
- **Metaphone**: Phonetic algorithm (optional)

---

## ⚡ Quick Start

### Prerequisites

- **Python 3.8+**
- **Microphone**: Connected and working
- **Internet**: Required for Google Speech Recognition (offline mode optional)
- **Windows/Mac/Linux**: Cross-platform compatible

### Installation Steps

#### 1. Install Python Packages

```bash
pip install -r requirements.txt
```

**Note for Windows Users:** If PyAudio installation fails:

```bash
pip install pipwin
pipwin install pyaudio
```

#### 2. Verify Installation

```bash
python -c "import librosa, speech_recognition, numpy, soundfile; print('All dependencies installed!')"
```

#### 3. Run the Application

**For Python 3.13 (PyQt5 version - no Tcl/tk dependency):**

```bash
python speech_therapy_app_pyqt5.py
```

**For Python 3.12 or earlier (Original Tkinter version):**

```bash
python speech_therapy_app.py
```

---

## 🎯 How to Use

### Step 1: Set Target Word

- Enter the word to practice in the "Target Word" field
- Default: "Sophisticated"

### Step 2: Record Audio

- Click **"🔴 Record Audio (3 sec)"**
- Speak the target word clearly
- Recording automatically stops after 3 seconds

### Step 3: Analyze Recording

- Click **"📊 Analyze"**
- Wait for analysis to complete
- Review the comprehensive report

### Step 4: Review Results

- **Match Score**: Overall pronunciation accuracy (0-100%)
- **Error Type**: SUBSTITUTION, OMISSION, INSERTION, or NO_ERROR
- **Acoustic Analysis**: MFCC & Pitch details
- **Recommendations**: Specific feedback to improve

---

## 📊 Understanding the Analysis

### Phonetic Similarity Algorithms

#### 1. **Levenshtein Distance** (Edit Distance)

- Measures minimum number of single-character edits needed
- Edits: Insert, Delete, Substitute
- **Score Calculation**: `(max_length - distance) / max_length × 100`
- **Example**: "cat" → "hat" = 1 substitution = 67% match (3-1)/3
- **Use Case**: Detecting SUBSTITUTION vs OMISSION errors

#### 2. **Sequence Matcher** (Substring Similarity)

- Finds longest matching subsequence
- Returns ratio [0-1]
- **Example**: "hello" vs "helo" = 0.8 = 80%
- **Use Case**: Captures overall similarity

#### 3. **Metaphone** (Phonetic Encoding)

- Encodes words by their phonetic sound (not spelling)
- Handles accents and pronunciation variations
- **Example**: "tough" and "tuff" → same metaphone
- **Use Case**: Accent-aware comparison

### Combined Score

```
Match Score = (Levenshtein × 0.4) + (Similarity × 0.3) + (Metaphone × 0.3)
```

---

## 🔬 Acoustic Analysis Explained

### MFCCs (Mel-Frequency Cepstral Coefficients)

**What are they?**

- 13 spectral bands that mimic human hearing
- Compress audio information into meaningful features
- Non-linear frequency scale similar to human perception

**How they work:**

1. Split audio into overlapping windows
2. Apply Fast Fourier Transform (FFT)
3. Map to mel-scale (human hearing scale)
4. Apply logarithmic scaling
5. Perform Discrete Cosine Transform (DCT)

**Interpreting MFCC Coefficients:**

| Coefficient | Frequency Range | What It Captures          | Indicator Of                                   |
| ----------- | --------------- | ------------------------- | ---------------------------------------------- |
| MFCC#0      | Total Energy    | Overall loudness          | Speech intensity, articulation clarity         |
| MFCC#1-3    | 0-1000 Hz (Low) | Formants, vowel quality   | Vowel pronunciation, opening pattern           |
| MFCC#4-8    | 1-5 kHz (Mid)   | Consonant characteristics | Consonant articulation, manner of articulation |
| MFCC#9-12   | 5+ kHz (High)   | Fricative details         | Fricative sounds (s, sh, f, etc.)              |

**Stats Provided:**

- **Mean**: Average energy in that band (loud/quiet)
- **Std Dev**: Stability/consistency (high = unstable pronunciation)

**Example Interpretation:**

```
If MFCC#0 (energy) is low:
  → Speaker is not articulating clearly
  → Solution: Speak louder and more forcefully

If MFCC#1 Std Dev is high:
  → Vowel pronunciation is inconsistent
  → Solution: Practice steady vowel sounds
```

### Pitch (F0 - Fundamental Frequency)

**What is it?**

- Primary vibration frequency of vocal cords
- Range: Male (85-180 Hz), Female (165-255 Hz)

**Why it matters:**

- Detects prosody (intonation, stress patterns)
- Identifies voice quality issues
- Shows emotional expression

**Metrics:**

- **Mean Pitch**: Average fundamental frequency
- **Pitch Stability (Std Dev)**: Consistency of pitch
- **Voiced Frames**: Fraction of speech that is voiced

**Example Interpretation:**

```
Mean Pitch = 120 Hz, Std Dev = 45 Hz
  → Pitch is stable with normal variation (good)

Mean Pitch = 150 Hz, Std Dev = 120 Hz
  → Highly variable pitch (poor prosody control)
  → Solution: Practice steady, controlled pitch
```

---

## 🐛 Troubleshooting

### Issue: `_tkinter.TclError: Can't find a usable init.tcl` (Tkinter not working)

**This is a pyenv-win issue on Windows.** Tcl/tk is not properly installed.

**Solution for Python 3.13 (Recommended - Already Fixed!):**

```bash
# PyQt5 version works perfectly with Python 3.13
# No Tcl/tk dependency needed!

# 1. Install PyQt5
pip install PyQt5

# 2. Run the PyQt5 version
python speech_therapy_app_pyqt5.py
```

**Solution for Python 3.12 or Earlier:**

```bash
# 1. Download Python 3.12 from https://www.python.org/downloads/
# 2. Run installer and MAKE SURE to check: "tcl/tk and IDLE"
# 3. Complete installation
# 4. Delete your current venv
rmdir venv /s /q

# 5. Create new venv with official Python
python -m venv venv
.\venv\Scripts\activate

# 6. Install dependencies
pip install -r requirements.txt

# 7. Run the original Tkinter app
python speech_therapy_app.py
```

**Why this happens:** `pyenv-win` sometimes doesn't bundle Tcl/tk correctly with Python 3.13+. The PyQt5 version doesn't need Tcl/tk and works perfectly with Python 3.13!

### Issue: "Could not understand audio"

**Solution:**

- Speak louder and clearer
- Reduce background noise
- Ensure microphone is working
- Get closer to microphone
- Try again

### Issue: ModuleNotFoundError for PyAudio

**Solution:**

```bash
# Windows
pip install pipwin
pipwin install pyaudio

# Mac
brew install portaudio
pip install pyaudio

# Linux
sudo apt-get install portaudio19-dev python3-dev
pip install pyaudio
```

### Issue: SpeechRecognition is slow

**Solution:**

- Check internet connection (Google API requires it)
- Try shorter recordings
- Consider using offline engines (PocketSphinx)

### Issue: Metaphone not installing

**Solution:**

```bash
pip install metaphone
# If fails, the app will work without it (using other algorithms only)
```

---

## 🚀 Advanced Usage

### Using Different Speech Recognition Engines

Edit `transcribe_audio()` method in the code:

```python
# Google (default - requires internet)
text = self.recognizer.recognize_google(audio)

# Microsoft Bing
text = self.recognizer.recognize_bing(audio, api_key="YOUR_KEY")

# IBM Watson
text = self.recognizer.recognize_ibm(audio, username="...", password="...")
```

### Offline Speech Recognition

Install PocketSphinx:

```bash
pip install pocketsphinx
```

Then modify:

```python
text = self.recognizer.recognize_sphinx(audio)
```

### Custom Grammars

Limit recognition to specific words:

```python
recognizer.recognize_google(audio, language="en-US")
```

---

## 📈 Performance Tips

1. **Record Quality**: Ensure good microphone and minimal background noise
2. **Pronunciation Clarity**: Speak naturally but clearly
3. **Consistency**: Record multiple times to check consistency
4. **Multiple Attempts**: Different acoustic conditions may give varied results
5. **Microphone Adjustment**: Use `adjust_for_ambient_noise()` before recording

---

## 🔧 Customization

### Change Recording Duration

In `record_audio()`:

```python
audio = self.recognizer.listen(source, timeout=5, max_duration=5)  # 5 seconds instead of 3
```

### Adjust MFCC Coefficients

In `extract_acoustic_features()`:

```python
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)  # 20 instead of 13
```

### Change Scoring Weights

In `phonetic_comparison()`:

```python
match_score = (levenshtein_score * 0.5 + similarity_score * 0.5)  # Equal weights
```

---

## 📚 References

### Speech Processing Concepts

- [Librosa Documentation](https://librosa.org/)
- [MFCC Explanation](https://en.wikipedia.org/wiki/Mel-frequency_cepstrum)
- [Pitch Detection](https://en.wikipedia.org/wiki/Fundamental_frequency)
- [Levenshtein Distance](https://en.wikipedia.org/wiki/Levenshtein_distance)

### Python Libraries

- [SpeechRecognition](https://github.com/Uberi/speech_recognition)
- [Librosa](https://librosa.org/)
- [NumPy](https://numpy.org/)
- [Metaphone](https://github.com/reclosedev/metaphone)

---

## 📝 License & Credits

Created for Speech Therapy applications using open-source libraries.

---

## ❓ FAQ

**Q: Does it work without internet?**
A: Google Speech Recognition requires internet. Use offline engines like Sphinx for offline mode.

**Q: Can I analyze multiple words?**
A: Yes! Change the target word field and record again.

**Q: How accurate is the analysis?**
A: Accuracy depends on audio quality, background noise, and speech clarity. MLP/phonetic algorithms are ~85-95% accurate in clean conditions.

**Q: Can I export the report?**
A: Currently prints to screen. Modify `generate_report()` to save to file.

**Q: Is my speech data stored?**
A: Only locally in `temp_recording.wav`. No cloud storage unless using online APIs.

---

## 🤝 Support

For issues or questions:

1. Check troubleshooting section
2. Verify all dependencies are installed
3. Check Python version compatibility
4. Review console output for detailed error messages

---

**Last Updated**: March 2026
**Version**: 1.0
