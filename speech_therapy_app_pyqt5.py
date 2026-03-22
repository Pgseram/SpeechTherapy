"""
Speech Therapy Application - PyQt5 Version
===========================================
Works with Python 3.13+ (no Tcl/tk dependency)

Analyzes user pronunciation and identifies speech problems using:
- Speech Recognition for transcription
- Phonetic similarity algorithms (Levenshtein distance & Metaphone)
- Librosa for acoustic analysis (MFCC & Pitch extraction)

Author: Speech Processing Engineer
"""

import sys
import numpy as np
import librosa
import soundfile as sf
import speech_recognition as sr
from difflib import SequenceMatcher
import warnings
import threading
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QTextEdit, QFrame, QScrollArea
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QThread
from PyQt5.QtGui import QFont, QColor

# Try to import optional phonetic modules
try:
    from metaphone import doublemetaphone
    METAPHONE_AVAILABLE = True
except ImportError:
    METAPHONE_AVAILABLE = False
    print("Warning: metaphone not installed. Using Levenshtein distance only.")

warnings.filterwarnings('ignore')


class AnalysisWorker(QObject):
    """Worker thread for running analysis without blocking UI."""
    finished = pyqtSignal()
    error = pyqtSignal(str)
    result_ready = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def __init__(self, analyzer, target_word):
        super().__init__()
        self.analyzer = analyzer
        self.target_word = target_word

    def run(self):
        """Execute analysis in background thread."""
        try:
            self.status_update.emit("⏳ Analyzing... Please wait.")
            
            target = self.target_word.strip().lower()
            
            # Step 1: Transcribe audio
            self.status_update.emit("📝 Transcribing audio...")
            transcribed_text = self.analyzer.transcribe_audio("temp_recording.wav")
            
            # Step 2: Extract acoustic features
            self.status_update.emit("🎵 Extracting acoustic features...")
            mfcc, pitch, duration = self.analyzer.extract_acoustic_features("temp_recording.wav")
            
            # Step 3: Perform phonetic comparison
            self.status_update.emit("🔤 Comparing pronunciation...")
            match_score, analysis = self.analyzer.phonetic_comparison(target, transcribed_text)
            
            # Step 4: Generate report
            self.status_update.emit("📊 Generating report...")
            report = self.analyzer.generate_report(
                target, transcribed_text, match_score, analysis, mfcc, pitch, duration
            )
            
            self.result_ready.emit(report)
            self.status_update.emit("✅ Analysis completed!")
            
        except Exception as e:
            error_msg = f"Error during analysis: {str(e)}"
            self.error.emit(error_msg)
            import traceback
            traceback.print_exc()
        
        self.finished.emit()


class RecordingWorker(QObject):
    """Worker thread for recording audio without blocking UI."""
    finished = pyqtSignal()
    error = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def __init__(self, analyzer):
        super().__init__()
        self.analyzer = analyzer

    def run(self):
        """Record audio in background thread."""
        try:
            self.status_update.emit("🔴 Recording... Speak now!")
            self.analyzer.record_audio()
            self.status_update.emit("✅ Recording completed! Click 'Analyze' to proceed.")
        except Exception as e:
            self.error.emit(f"Recording error: {str(e)}")
            self.status_update.emit(f"❌ Error: {str(e)}")
        
        self.finished.emit()


class SpeechTherapyApp(QMainWindow):
    """Main PyQt5 application for speech therapy analysis."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎤 Speech Therapy Analyzer")
        self.setGeometry(100, 100, 900, 800)
        
        # Create analyzer instance
        self.analyzer = SpeechAnalyzer()
        self.recording_worker = None
        self.analysis_worker = None
        self.recording_thread = None
        self.analysis_thread = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the UI components."""
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout()
        
        # Title
        title = QLabel("🎤 Speech Therapy Analyzer")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Target word section
        target_layout = QHBoxLayout()
        target_label = QLabel("Target Word:")
        target_label_font = QFont()
        target_label_font.setBold(True)
        target_label.setFont(target_label_font)
        target_layout.addWidget(target_label)
        
        self.target_input = QLineEdit()
        self.target_input.setText("Sophisticated")
        target_layout.addWidget(self.target_input)
        layout.addLayout(target_layout)
        
        # Buttons layout
        button_layout = QHBoxLayout()
        
        self.record_btn = QPushButton("🔴 Record Audio (3 sec)")
        self.record_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                font-weight: bold;
                padding: 10px;
                border-radius: 5px;
                font-size: 11pt;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
            QPushButton:pressed {
                background-color: #a93226;
            }
        """)
        self.record_btn.clicked.connect(self.start_recording)
        button_layout.addWidget(self.record_btn)
        
        self.analyze_btn = QPushButton("📊 Analyze")
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                font-weight: bold;
                padding: 10px;
                border-radius: 5px;
                font-size: 11pt;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1f618d;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.analyze_btn.setEnabled(False)
        button_layout.addWidget(self.analyze_btn)
        layout.addLayout(button_layout)
        
        # Status label
        self.status_label = QLabel("Ready to record...")
        self.status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
        
        # Results text area
        results_label = QLabel("Analysis Results")
        results_label_font = QFont()
        results_label_font.setBold(True)
        results_label.setFont(results_label_font)
        layout.addWidget(results_label)
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setStyleSheet("background-color: white; font-family: Courier; font-size: 10pt;")
        layout.addWidget(self.results_text)
        
        # Footer
        footer = QLabel("💡 Tip: Speak clearly and naturally when recording.")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: #7f8c8d; font-size: 9pt;")
        layout.addWidget(footer)
        
        main_widget.setLayout(layout)
    
    def start_recording(self):
        """Start recording in background thread."""
        if self.recording_thread is None or not self.recording_thread.isRunning():
            self.record_btn.setEnabled(False)
            self.analyze_btn.setEnabled(False)
            
            # Clean up previous thread if it exists
            if self.recording_thread is not None:
                self.recording_thread.quit()
                self.recording_thread.wait()
            
            # Create and start worker thread
            self.recording_worker = RecordingWorker(self.analyzer)
            self.recording_thread = QThread()
            self.recording_worker.moveToThread(self.recording_thread)
            
            self.recording_worker.finished.connect(self.recording_thread.quit)
            self.recording_thread.finished.connect(self.on_recording_finished)
            self.recording_worker.status_update.connect(self.update_status)
            self.recording_worker.error.connect(self.on_recording_error)
            
            self.recording_thread.started.connect(self.recording_worker.run)
            self.recording_thread.start()
    
    def on_recording_finished(self):
        """Called when recording finishes."""
        self.record_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
    
    def on_recording_error(self, error_msg):
        """Called when recording encounters error."""
        self.status_label.setText(error_msg)
        self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        self.record_btn.setEnabled(True)
    
    def start_analysis(self):
        """Start analysis in background thread."""
        if self.analyzer.audio_data is None:
            self.status_label.setText("❌ No recording found. Please record first.")
            self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
            return
        
        self.analyze_btn.setEnabled(False)
        self.results_text.clear()
        
        # Clean up previous thread if it exists
        if self.analysis_thread is not None:
            self.analysis_thread.quit()
            self.analysis_thread.wait()
        
        # Create and start worker thread
        target_word = self.target_input.text()
        self.analysis_worker = AnalysisWorker(self.analyzer, target_word)
        self.analysis_thread = QThread()
        self.analysis_worker.moveToThread(self.analysis_thread)
        
        self.analysis_worker.finished.connect(self.analysis_thread.quit)
        self.analysis_thread.finished.connect(self.on_analysis_finished)
        self.analysis_worker.result_ready.connect(self.display_results)
        self.analysis_worker.status_update.connect(self.update_status)
        self.analysis_worker.error.connect(self.on_analysis_error)
        
        self.analysis_thread.started.connect(self.analysis_worker.run)
        self.analysis_thread.start()
    
    def on_analysis_finished(self):
        """Called when analysis finishes."""
        self.analyze_btn.setEnabled(True)
    
    def on_analysis_error(self, error_msg):
        """Called when analysis encounters error."""
        self.results_text.setText(error_msg)
        self.status_label.setText(f"❌ {error_msg}")
        self.status_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        self.analyze_btn.setEnabled(True)
    
    def update_status(self, message):
        """Update status label."""
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color: #f39c12; font-weight: bold;")
    
    def display_results(self, report):
        """Display analysis results."""
        self.results_text.setText(report)
        self.status_label.setText("✅ Analysis completed!")
        self.status_label.setStyleSheet("color: #27ae60; font-weight: bold;")
    
    def closeEvent(self, event):
        """Handle application close event and clean up threads."""
        # Wait for threads to finish
        if self.recording_thread is not None and self.recording_thread.isRunning():
            self.recording_thread.quit()
            self.recording_thread.wait()
        
        if self.analysis_thread is not None and self.analysis_thread.isRunning():
            self.analysis_thread.quit()
            self.analysis_thread.wait()
        
        event.accept()


class SpeechAnalyzer:
    """Core speech analysis engine."""
    
    def __init__(self):
        self.audio_data = None
        self.sample_rate = 16000
        self.recognizer = sr.Recognizer()
    
    def record_audio(self):
        """Record audio from microphone."""
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                audio = self.recognizer.listen(source, timeout=4, phrase_time_limit=3)
            
            data = np.frombuffer(audio.get_raw_data(), np.int16).astype(np.float32) / 32768.0
            self.audio_data = data
            sf.write("temp_recording.wav", data, self.sample_rate)
            
        except Exception as e:
            print(f"Recording error: {e}")
            raise
    
    def transcribe_audio(self, filename):
        """Transcribe audio using Google Speech Recognition."""
        try:
            with sr.AudioFile(filename) as source:
                audio = self.recognizer.record(source)
            #text = self.recognizer.recognize_google(audio)
            text = self.recognizer.recognize_sphinx(audio)
            return text.lower()
        except sr.UnknownValueError:
            print(f"Transcription error: Could not understand audio (no speech detected or too much noise)")
            return ""
        except sr.RequestError as e:
            print(f"Transcription error: Google Speech API request failed - {e}")
            return ""
        except Exception as e:
            print(f"Transcription error: {type(e).__name__}: {e}")
            return ""
    
    def extract_acoustic_features(self, filename):
        """Extract MFCC and Pitch features."""
        try:
            y, sr = librosa.load(filename, sr=self.sample_rate)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Extract MFCCs
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Extract pitch
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if pitch_values:
                pitch_mean = np.mean(pitch_values)
                pitch_std = np.std(pitch_values)
            else:
                pitch_mean, pitch_std = 0, 0
            
            return {
                'mfcc_mean': mfcc_mean,
                'mfcc_std': mfcc_std,
                'mfcc_raw': mfcc
            }, {
                'mean': pitch_mean,
                'std': pitch_std,
                'values': pitch_values
            }, duration
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return {}, {}, 0
    
    @staticmethod
    def levenshtein_distance(s1, s2):
        """Calculate Levenshtein distance between two strings."""
        if len(s1) < len(s2):
            return SpeechAnalyzer.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def phonetic_comparison(self, target_word, transcribed_text):
        """Compare target word with transcribed text."""
        if not transcribed_text.strip():
            return 0, {
                'transcribed': 'No speech detected',
                'levenshtein_distance': 0,
                'levenshtein_score': 0,
                'similarity_score': 0,
                'metaphone_score': 0,
                'error_type': 'NO_SPEECH',
                'reason': 'Speech recognition failed'
            }
        
        first_word = transcribed_text.split()[0]
        
        # Levenshtein distance
        distance = self.levenshtein_distance(target_word, first_word)
        max_len = max(len(target_word), len(first_word))
        levenshtein_score = ((max_len - distance) / max_len * 100) if max_len > 0 else 100
        
        # Sequence matcher
        ratio = SequenceMatcher(None, target_word, first_word).ratio()
        similarity_score = ratio * 100
        
        # Metaphone
        metaphone_score = 0
        if METAPHONE_AVAILABLE:
            target_metaphone = doublemetaphone(target_word)[0] or doublemetaphone(target_word)[1]
            transcribed_metaphone = doublemetaphone(first_word)[0] or doublemetaphone(first_word)[1]
            
            if target_metaphone and transcribed_metaphone:
                metaphone_match = target_metaphone == transcribed_metaphone
                metaphone_score = 100 if metaphone_match else 30
        
        # Combined score
        if METAPHONE_AVAILABLE:
            match_score = (levenshtein_score * 0.4 + similarity_score * 0.3 + metaphone_score * 0.3)
        else:
            match_score = (levenshtein_score * 0.5 + similarity_score * 0.5)
        
        # Error type
        error_type, reason = self.identify_error_type(target_word, first_word, distance)
        
        analysis = {
            'transcribed': first_word,
            'levenshtein_distance': distance,
            'levenshtein_score': levenshtein_score,
            'similarity_score': similarity_score,
            'metaphone_score': metaphone_score if METAPHONE_AVAILABLE else None,
            'error_type': error_type,
            'reason': reason
        }
        
        return round(match_score, 2), analysis
    
    @staticmethod
    def identify_error_type(target, transcribed, distance):
        """Identify the type of speech error."""
        if distance == 0:
            return "NO_ERROR", "Perfect match!"
        
        if len(transcribed) < len(target):
            missing_count = len(target) - len(transcribed)
            return "OMISSION", f"Missing {missing_count} sound(s). Expected '{target}', got '{transcribed}'"
        
        elif len(transcribed) > len(target):
            extra_count = len(transcribed) - len(target)
            return "INSERTION", f"Extra {extra_count} sound(s). Expected '{target}', got '{transcribed}'"
        
        else:
            return "SUBSTITUTION", f"Wrong sound(s). Expected '{target}', got '{transcribed}'"
    
    def generate_report(self, target, transcribed, score, analysis, mfcc, pitch, duration):
        """Generate comprehensive analysis report."""
        report = f"""
{'='*70}
                 SPEECH THERAPY ANALYSIS REPORT
{'='*70}

Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

TARGET WORD:        {target.upper()}
TRANSCRIBED:        {analysis['transcribed'].upper()}

{'='*70}
PHONETIC ANALYSIS
{'='*70}

Overall Match Score: {score}% {'🟢' if score >= 80 else '🟡' if score >= 50 else '🔴'}

Phonetic Similarity Scores:
  • Levenshtein Match:  {analysis['levenshtein_score']:.1f}%
  • String Similarity:   {analysis['similarity_score']:.1f}%
  • Edit Distance:       {analysis['levenshtein_distance']} differences

Error Analysis:
  • Error Type:        {analysis['error_type']}
  • Details:           {analysis['reason']}

{'='*70}
ACOUSTIC ANALYSIS
{'='*70}

Recording Duration:    {duration:.2f} seconds

Pitch Analysis (F0 - Fundamental Frequency):
  • Mean Pitch:        {pitch['mean']:.1f} Hz
  • Pitch Stability:    {pitch['std']:.1f} Hz (std dev)
  • Voiced Frames:      {len(pitch['values'])} out of ~{int(duration * 100)}

  💡 Interpretation:
     - Normal adult pitch: Male 85-180 Hz, Female 165-255 Hz
     - High variation (std dev) = unstable prosody
     - Low pitch = potential voice quality issues

MFCC Analysis (Mel-Frequency Cepstral Coefficients):
  13 spectral bands extracted (each captures frequency characteristics):

  Coefficient Statistics:
"""
        
        for i in range(len(mfcc['mfcc_mean'])):
            mean = mfcc['mfcc_mean'][i]
            std = mfcc['mfcc_std'][i]
            report += f"    MFCC#{i:2d}: Mean={mean:7.2f}, Std={std:6.2f}\n"
        
        report += f"""
  💡 Interpretation:
     - MFCC[0] = Energy (loudness)
     - MFCC[1-3] = Lower frequencies (formants, vowel quality)
     - MFCC[4-8] = Mid frequencies (consonant characteristics)
     - MFCC[9-12] = Higher frequencies (fricative details)
     
     - Variations indicate sound substitutions
     - Low energy = weak articulation
     - Unstable coefficients = pronunciation inconsistency

{'='*70}
FEEDBACK & RECOMMENDATIONS
{'='*70}
"""
        
        if score >= 95:
            report += """
Status: ✅ EXCELLENT
Your pronunciation is near-perfect! Keep practicing to maintain consistency.
"""
        elif score >= 80:
            report += """
Status: 🟢 GOOD
Your pronunciation is mostly correct with minor issues.
"""
        elif score >= 60:
            report += """
Status: 🟡 FAIR
Your pronunciation needs improvement. Focus on the identified error.
"""
        else:
            report += """
Status: 🔴 NEEDS WORK
Significant pronunciation error detected. Practice the correct sound.
"""
        
        if analysis['error_type'] == "NO_SPEECH":
            report += """
→ Suggestion: Speak louder and clearer. Make sure your microphone is working.
"""
        elif analysis['error_type'] == "OMISSION":
            report += f"""
→ Suggestion: You're omitting sounds. Practice saying each sound slowly:
   Target:      {target.upper()}
   You said:    {analysis['transcribed'].upper()}
   
   Try to enunciate the missing sounds clearly.
"""
        elif analysis['error_type'] == "INSERTION":
            report += f"""
→ Suggestion: You're adding extra sounds. Try to pronounce more carefully:
   Target:      {target.upper()}
   You said:    {analysis['transcribed'].upper()}
   
   Avoid adding extra syllables or sounds.
"""
        elif analysis['error_type'] == "SUBSTITUTION":
            report += f"""
→ Suggestion: You're using the wrong sound. Practice the correct pronunciation:
   Target:      {target.upper()}
   You said:    {analysis['transcribed'].upper()}
   
   Listen carefully to the correct pronunciation and repeat.
"""
        elif analysis['error_type'] == "NO_ERROR":
            report += """
→ Suggestion: Great job! Continue practicing to build confidence and consistency.
"""
        
        report += f"""
{'='*70}
NEXT STEPS:
1. Listen to your recording and compare with the target
2. Practice the identified problem sound in isolation
3. Record again and aim for a higher score
4. Repeat until you consistently achieve >90%

{'='*70}
"""
        return report


def main():
    """Main entry point."""
    app = QApplication(sys.argv)
    window = SpeechTherapyApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
