# 🎤 Speech Therapy Application

> An intelligent speech analysis system that helps users improve pronunciation by analyzing acoustic and phonetic characteristics of recorded speech.

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Production Ready](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)]()

---

## ✨ Features

### 🎙️ **Audio Capture & Processing**

- Real-time microphone recording (Tkinter GUI)
- Automatic ambient noise adjustment
- 3-second recording window (configurable)
- Automatic audio file saving for analysis

### 🗣️ **Speech Transcription**

- Google Speech-to-Text API integration
- High-accuracy transcription in multiple languages
- Offline mode support (PocketSphinx)
- Real-time transcription feedback

### 🔤 **Phonetic Comparison**

- **Levenshtein Distance**: Compute edit distance between target and spoken word
- **Sequence Matching**: String similarity algorithm
- **Metaphone**: Phonetic encoding for accent-aware matching
- **Combined Scoring**: Weighted average of multiple algorithms

### 🎵 **Acoustic Analysis**

- **MFCC Extraction**: 13-coefficient mel-frequency cepstral coefficient analysis
- **Pitch Detection**: Fundamental frequency extraction using Piptrack algorithm
- **Formant Analysis**: Frequency band energy statistics
- **Detailed Statistics**: Mean and standard deviation for each acoustic feature

### 🔍 **Error Identification**

- **Substitution Detection**: Wrong sound used (e.g., "d" instead of "th")
- **Omission Detection**: Missing sound (e.g., omitting final consonant)
- **Insertion Detection**: Extra sound (e.g., adding extra vowel)
- **Match Score**: 0-100% pronunciation accuracy

### 💡 **Intelligent Feedback**

- Personalized corrective suggestions
- Specific practicing techniques
- Comparative analysis with target pronunciation
- Visual performance ratings (Excellent/Good/Fair/Needs Work)

### 📊 **Comprehensive Reporting**

- Detailed analysis report with all metrics
- Acoustic feature breakdown
- Error type classification
- Performance recommendations
- Exportable results

---

## 🚀 Quick Start

### Installation

```bash
# Clone or download the repository
cd SpeechTherapy

# Install dependencies
pip install -r requirements.txt

# (Windows only - if PyAudio fails)
pip install pipwin
pipwin install pyaudio
```

### Running the Application

```bash
# Launch GUI application
python speech_therapy_app.py

# Or use programmatic interface
python speech_analysis_programmatic.py
```

### Basic Usage

1. **Set Target Word**: Enter the word you want to practice
2. **Record**: Click "Record Audio" and speak the word clearly
3. **Analyze**: Click "Analyze" to process the recording
4. **Review**: Read the detailed feedback and recommendations

---

## 📁 Project Structure

```
SpeechTherapy/
├── speech_therapy_app.py                 # Main GUI application (Tkinter)
├── speech_analysis_programmatic.py       # Non-GUI API for integration
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
├── SETUP_AND_USAGE.md                    # Detailed setup guide
└── TECHNICAL_DOCUMENTATION.md            # Algorithm explanations
```

---

## 🎯 How It Works

### 1️⃣ Audio Acquisition

```
Microphone → Recording Handler → Audio File (WAV, 16-bit, 16kHz)
```

- Uses `SpeechRecognition` library for audio capture
- Automatic ambient noise adjustment
- Saves to temporary file for processing

### 2️⃣ Transcription

```
Audio File → Speech-to-Text → Recognized Word
```

- Google Speech API converts audio to text
- Automatic lowercasing for consistency
- First word extracted for comparison

### 3️⃣ Phonetic Comparison

```
Target Word → Phonetic Similarity Algorithms → Match Score (0-100%)
Recognized Word ↓
                ├→ Levenshtein Distance (40% weight)
                ├→ Sequence Matching (30% weight)
                └→ Metaphone Algorithm (30% weight)
```

**Algorithms Explained**:

| Algorithm       | Purpose                      | Metric                       |
| --------------- | ---------------------------- | ---------------------------- |
| **Levenshtein** | Edit distance (edits needed) | (len - distance) / len × 100 |
| **Sequence**    | Substring matching ratio     | matches / total × 100        |
| **Metaphone**   | Phonetic similarity          | Match (100) or Not (0)       |

### 4️⃣ Acoustic Analysis

```
Audio File → Librosa Feature Extraction → Acoustic Features
             ├→ MFCC (13 coefficients)
             └→ Pitch/F0 (Fundamental frequency)
```

**MFCC (Mel-Frequency Cepstral Coefficients)**:

- Represent audio spectrum on mel-scale (human hearing)
- 13 frequency bands capturing different aspects
- Mean and std deviation for each band
- Indicates pronunciation consistency

**Pitch (F0)**:

- Fundamental frequency of vocal cords
- Mean pitch (Hz) and stability (std dev)
- Shows prosody and emotional content

### 5️⃣ Error Identification

```
Comparison Results → Error Classification
                     ├→ OMISSION (missing sounds) - if shorter
                     ├→ INSERTION (extra sounds) - if longer
                     ├→ SUBSTITUTION (wrong sounds) - if same length
                     └→ NO_ERROR (perfect match) - if identical
```

### 6️⃣ Feedback Generation

```
All Analysis Results → Recommendation Engine → Personalized Feedback
                       ├→ Score interpretation
                       ├→ Error explanation
                       ├→ Specific practice techniques
                       └→ Next steps
```

---

## 📊 Understanding Results

### Match Score Ratings

| Score   | Rating               | Status        | Action                 |
| ------- | -------------------- | ------------- | ---------------------- |
| 95-100% | ⭐⭐⭐⭐⭐ Excellent | ✅ Perfect    | Maintain consistency   |
| 80-94%  | ⭐⭐⭐⭐ Good        | 🟢 Good       | Continue practice      |
| 60-79%  | ⭐⭐⭐ Fair          | 🟡 Fair       | Focus on error type    |
| 40-59%  | ⭐⭐ Poor            | 🔴 Needs Work | Intensive practice     |
| 0-39%   | ⭐ Very Poor         | 🔴 Critical   | Seek professional help |

### MFCC Interpretation Guide

```
MFCC#0:    Energy/Loudness
           ├─ HIGH   → Strong articulation
           └─ LOW    → Weak, unclear speech

MFCC#1-3:  Vowel Quality (Low Frequencies)
           ├─ HIGH MEAN     → Open mouth vowels (a, o)
           ├─ LOW MEAN      → Closed mouth vowels (e, i, u)
           └─ HIGH STD DEV  → Inconsistent vowel production

MFCC#4-8:  Consonant Articulation (Mid Frequencies)
           ├─ HIGH   → Well-articulated consonants
           └─ LOW    → Weak consonant articulation

MFCC#9-12: Fricative Details (High Frequencies)
           ├─ HIGH   → Clear fricatives (s, sh, f)
           └─ LOW    → Weak fricatives
```

### Pitch Analysis Guide

```
Mean Pitch:
- Male <90 Hz        → Very deep voice
- Male 90-180 Hz     → Normal range ✓
- Female <150 Hz     → Low for female
- Female 150-255 Hz  → Normal range ✓
- Female >260 Hz     → High-pitched

Pitch Std Dev (Stability):
- <10 Hz             → Very monotone
- 10-50 Hz           → Normal variation ✓
- >50 Hz             → Very expressive/variable
```

---

## 🔧 Configuration & Customization

### Adjust Recording Duration

```python
# In speech_therapy_app.py, modify record_audio():
audio = self.recognizer.listen(source, timeout=5, max_duration=5)  # 5 seconds
```

### Change Target Scoring Algorithm

```python
# In speech_therapy_app.py, modify phonetic_comparison():
match_score = (levenshtein_score * 0.6 + similarity_score * 0.4)  # Adjust weights
```

### Increase MFCC Resolution

```python
# In extract_acoustic_features():
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)  # 20 instead of 13
```

### Use Different Speech Recognition Engine

```python
# In transcribe_audio(), replace with:
text = self.recognizer.recognize_bing(audio, api_key="YOUR_KEY")      # Microsoft
text = self.recognizer.recognize_ibm(audio, username="...", password="...")  # IBM
text = self.recognizer.recognize_sphinx(audio)  # Offline (PocketSphinx)
```

---

## 💻 API Usage (Programmatic)

### Example 1: Simple Recording & Analysis

```python
from speech_analysis_programmatic import SpeechAnalyzer

analyzer = SpeechAnalyzer()

# Record audio
audio_data, sr = analyzer.record_audio(duration=3, output_file="recording.wav")

# Analyze
results = analyzer.compare_pronunciation("sophisticated", "recording.wav")

# Print results
analyzer.print_report(results)
```

### Example 2: Batch Analysis

```python
words = ["hello", "world", "python"]

for word in words:
    print(f"Analyzing: {word}")
    audio_data, sr = analyzer.record_audio(duration=3, output_file=f"{word}.wav")
    results = analyzer.compare_pronunciation(word, f"{word}.wav")
    analyzer.print_report(results)
```

### Example 3: Extract Features Only

```python
# Get just MFCCs
mfcc_data = analyzer.extract_mfcc("recording.wav", n_mfcc=13)
print(f"MFCC shape: {mfcc_data['raw'].shape}")  # (13, num_frames)

# Get just pitch
pitch_data = analyzer.extract_pitch("recording.wav")
print(f"Mean pitch: {pitch_data['mean']} Hz")
```

---

## 🧪 Testing

### Test Cases

```python
# Test Levenshtein distance
from speech_therapy_app import SpeechTherapyApp

app = SpeechTherapyApp(None)
distance = app.levenshtein_distance("cat", "hat")
assert distance == 1, "Substitution not detected"

# Test error identification
error_type, reason = app.identify_error_type("cat", "ca", 1)
assert error_type == "OMISSION", "Omission not identified"
```

### Verification

```bash
# Check all imports work
python -c "from speech_therapy_app import *; print('✅ All imports OK')"

# Test microphone
python -c "import speech_recognition as sr; sr.Microphone().default_microphone"
```

---

## 📚 Documentation

- **[SETUP_AND_USAGE.md](SETUP_AND_USAGE.md)** - Complete setup guide, troubleshooting, customization
- **[TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)** - Deep dive into algorithms, formulas, mathematics

### Key Topics Covered:

- ✅ System Architecture
- ✅ Phonetic Algorithm Details (Levenshtein, Metaphone, Sequence Matching)
- ✅ MFCC Extraction Pipeline (Step-by-step)
- ✅ Pitch Detection Algorithm (Piptrack)
- ✅ Error Classification Logic
- ✅ Performance Metrics & Benchmarks
- ✅ Mathematical Formulas & Examples

---

## 🐛 Troubleshooting

### Issue: "Could not understand audio"

```bash
# Solutions:
1. Speak louder and clearer
2. Reduce background noise
3. Check microphone is working: python -c "import pyaudio; print('OK')"
4. Try recording again
```

### Issue: ModuleNotFoundError

```bash
# Reinstall dependencies:
pip install --upgrade -r requirements.txt

# For PyAudio on Windows:
pip install pipwin
pipwin install pyaudio
```

### Issue: Metaphone not found

```bash
# Install it:
pip install metaphone

# If fails, app will work without it (uses other algorithms)
```

### Issue: Google API Rate Limit

```bash
# Solution:
- Wait 24 hours (temporary limit)
- Or use offline recognition: recognize_sphinx()
- Or use different API: Bing, IBM, etc.
```

---

## 🌟 Use Cases

- **Speech Therapy**: Professional therapists analyzing patient pronunciation
- **Language Learning**: ESL/Foreign language students practicing pronunciation
- **Accent Reduction**: Non-native speakers improving accent
- **Voice Training**: Actors, singers checking articulation
- **Stuttering Therapy**: Analyzing speech fluency
- **Hearing Assessment**: Audiologists testing speech perception
- **Research**: Linguists studying speech patterns
- **Education**: Teachers evaluating student pronunciation

---

## 📈 Roadmap

- [ ] Web interface (Flask/Django)
- [ ] Database for progress tracking
- [ ] Multiple language support
- [ ] Real-time visualization of MFCCs
- [ ] Comparison with native speaker recordings
- [ ] Mobile app (iOS/Android)
- [ ] Computer vision for mouth position analysis
- [ ] Machine learning-based error detection (CTC/RNN)

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- Better phonetic algorithms
- Multi-language support
- Performance optimization
- UI/UX enhancements
- Documentation improvements
- Bug reports

---

## 📄 License

MIT License - See LICENSE file for details

---

## 👤 Author

**Speech Processing Engineer**

- Focus: Audio processing, speech recognition, acoustic analysis
- Created: March 2026

---

## 🙏 Acknowledgments

Built with:

- [Librosa](https://librosa.org/) - Audio analysis
- [SpeechRecognition](https://github.com/Uberi/speech_recognition) - Speech-to-text
- [NumPy](https://numpy.org/) - Numerical computing
- [MetaPhone](https://github.com/reclosedev/metaphone) - Phonetic matching
- [PyAudio](https://pyaudio.readthedocs.io/) - Audio I/O
- [SoundFile](https://github.com/bastibe/SoundFile) - Audio file handling

---

## 📞 Support

For issues or questions:

1. Check [SETUP_AND_USAGE.md](SETUP_AND_USAGE.md) troubleshooting section
2. Review [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) for algorithm details
3. Check Python version: `python --version` (needs 3.8+)
4. Verify dependencies: `pip list | grep -E "librosa|speech|numpy"`

---

## 🔗 Quick Links

| Resource             | Link                                                 |
| -------------------- | ---------------------------------------------------- |
| Librosa Docs         | https://librosa.org/                                 |
| Speech Recognition   | https://github.com/Uberi/speech_recognition          |
| MFCC Explained       | https://en.wikipedia.org/wiki/Mel-frequency_cepstrum |
| Levenshtein Distance | https://en.wikipedia.org/wiki/Levenshtein_distance   |

---

**Version**: 1.0  
**Status**: ✅ Production Ready  
**Last Updated**: March 2026

⭐ If you find this useful, please star the repository!
