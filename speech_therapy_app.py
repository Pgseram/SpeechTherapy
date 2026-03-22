"""
Speech Therapy Application
===========================
Analyzes user pronunciation and identifies speech problems using:
- Speech Recognition for transcription
- Phonetic similarity algorithms (Levenshtein distance & Metaphone)
- Librosa for acoustic analysis (MFCC & Pitch extraction)

Author: Speech Processing Engineer
"""

import tkinter as tk
from tkinter import messagebox, scrolledtext
import threading
import numpy as np
import librosa
import soundfile as sf
import speech_recognition as sr
from difflib import SequenceMatcher
import warnings
import os
from datetime import datetime

# Try to import optional phonetic modules
try:
    from metaphone import doublemetaphone
    METAPHONE_AVAILABLE = True
except ImportError:
    METAPHONE_AVAILABLE = False
    print("Warning: metaphone not installed. Using Levenshtein distance only.")

warnings.filterwarnings('ignore')


class SpeechTherapyApp:
    """Main application class for speech therapy analysis."""
    
    def __init__(self, root):
        """Initialize the Speech Therapy Application GUI."""
        self.root = root
        self.root.title("Speech Therapy Application")
        self.root.geometry("900x800")
        self.root.configure(bg='#f0f0f0')
        
        # Audio recording variables
        self.is_recording = False
        self.audio_data = None
        self.sample_rate = 16000
        self.recognizer = sr.Recognizer()
        
        self.setup_gui()
    
    def setup_gui(self):
        """Setup the GUI components."""
        
        # Title Label
        title = tk.Label(
            self.root,
            text="🎤 Speech Therapy Analyzer",
            font=("Helvetica", 18, "bold"),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        title.pack(pady=10)
        
        # Target Word Frame
        target_frame = tk.Frame(self.root, bg='#f0f0f0')
        target_frame.pack(pady=5, padx=20, fill='x')
        
        tk.Label(target_frame, text="Target Word:", font=("Helvetica", 11, "bold"), bg='#f0f0f0').pack(side='left')
        self.target_word = tk.StringVar(value="Sophisticated")
        tk.Entry(target_frame, textvariable=self.target_word, font=("Helvetica", 11), width=30).pack(side='left', padx=10)
        
        # Recording Controls Frame
        control_frame = tk.Frame(self.root, bg='#f0f0f0')
        control_frame.pack(pady=15)
        
        self.record_btn = tk.Button(
            control_frame,
            text="🔴 Record Audio (3 sec)",
            command=self.start_recording,
            font=("Helvetica", 11, "bold"),
            bg='#e74c3c',
            fg='white',
            padx=20,
            pady=10,
            width=20
        )
        self.record_btn.pack(side='left', padx=5)
        
        self.analyze_btn = tk.Button(
            control_frame,
            text="📊 Analyze",
            command=self.analyze_recording,
            font=("Helvetica", 11, "bold"),
            bg='#3498db',
            fg='white',
            padx=20,
            pady=10,
            width=20,
            state='disabled'
        )
        self.analyze_btn.pack(side='left', padx=5)
        
        # Status Label
        self.status_label = tk.Label(
            self.root,
            text="Ready to record...",
            font=("Helvetica", 10),
            bg='#f0f0f0',
            fg='#27ae60'
        )
        self.status_label.pack(pady=5)
        
        # Results Frame with Scrollbar
        results_frame = tk.Frame(self.root, bg='white', relief='sunken', bd=2)
        results_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        tk.Label(results_frame, text="Analysis Results", font=("Helvetica", 12, "bold"), bg='white').pack(anchor='w', padx=10, pady=5)
        
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            font=("Courier", 10),
            wrap=tk.WORD,
            height=20,
            bg='white',
            fg='#2c3e50'
        )
        self.results_text.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Footer
        footer = tk.Label(
            self.root,
            text="💡 Tip: Speak clearly and naturally when recording.",
            font=("Helvetica", 9),
            bg='#f0f0f0',
            fg='#7f8c8d',
            wraplength=800
        )
        footer.pack(pady=5)
    
    def start_recording(self):
        """Start audio recording in a separate thread."""
        if not self.is_recording:
            self.is_recording = True
            self.record_btn.config(state='disabled')
            self.analyze_btn.config(state='disabled')
            self.status_label.config(text="🔴 Recording... Speak now!", fg='#e74c3c')
            self.root.update()
            
            # Run recording in separate thread
            thread = threading.Thread(target=self.record_audio)
            thread.daemon = True
            thread.start()
    
    def record_audio(self):
        """Record audio from microphone."""
        try:
            with sr.Microphone() as source:
                # Adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=0.2)
                
                # Record for 3 seconds
                print("Recording...")
                audio = self.recognizer.listen(source, timeout=4, phrase_time_limit=3)
            
            # Convert to numpy array
            data = np.frombuffer(audio.get_raw_data(), np.int16).astype(np.float32) / 32768.0
            self.audio_data = data
            
            # Save recorded audio for analysis
            self.save_audio("temp_recording.wav")
            
            # Update UI
            self.is_recording = False
            self.record_btn.config(state='normal')
            self.analyze_btn.config(state='normal')
            self.status_label.config(text="✅ Recording completed! Click 'Analyze' to proceed.", fg='#27ae60')
            self.root.update()
            
        except sr.UnknownValueError:
            self.is_recording = False
            self.record_btn.config(state='normal')
            self.status_label.config(text="❌ Could not understand audio. Please try again.", fg='#e74c3c')
            self.root.update()
        except Exception as e:
            self.is_recording = False
            self.record_btn.config(state='normal')
            self.status_label.config(text=f"❌ Error: {str(e)}", fg='#e74c3c')
            self.root.update()
            print(f"Recording error: {e}")
    
    def save_audio(self, filename):
        """Save recorded audio to file."""
        if self.audio_data is not None:
            sf.write(filename, self.audio_data, self.sample_rate)
    
    def analyze_recording(self):
        """Analyze the recorded audio."""
        if self.audio_data is None:
            messagebox.showwarning("No Recording", "Please record audio first!")
            return
        
        self.analyze_btn.config(state='disabled')
        self.results_text.delete(1.0, tk.END)
        self.status_label.config(text="⏳ Analyzing... Please wait.", fg='#f39c12')
        self.root.update()
        
        # Run analysis in separate thread
        thread = threading.Thread(target=self.run_analysis)
        thread.daemon = True
        thread.start()
    
    def run_analysis(self):
        """Execute the full analysis pipeline."""
        try:
            target_word = self.target_word.get().strip().lower()
            
            # Step 1: Transcribe audio
            transcribed_text = self.transcribe_audio("temp_recording.wav")
            
            # Step 2: Extract acoustic features
            mfcc, pitch, duration = self.extract_acoustic_features("temp_recording.wav")
            
            # Step 3: Perform phonetic comparison
            match_score, analysis = self.phonetic_comparison(target_word, transcribed_text)
            
            # Step 4: Generate report
            report = self.generate_report(
                target_word,
                transcribed_text,
                match_score,
                analysis,
                mfcc,
                pitch,
                duration
            )
            
            # Display report
            self.results_text.insert(tk.END, report)
            self.status_label.config(text="✅ Analysis completed!", fg='#27ae60')
            self.analyze_btn.config(state='normal')
            
        except Exception as e:
            error_msg = f"Error during analysis: {str(e)}"
            self.results_text.insert(tk.END, error_msg)
            self.status_label.config(text=f"❌ {error_msg}", fg='#e74c3c')
            self.analyze_btn.config(state='normal')
            print(f"Analysis error: {e}")
            import traceback
            traceback.print_exc()
        
        self.root.update()
    
    def transcribe_audio(self, filename):
        """
        Transcribe audio using Google Speech Recognition.
        
        Returns:
            str: The transcribed text, or empty string if recognition failed.
        """
        try:
            with sr.AudioFile(filename) as source:
                audio = self.recognizer.record(source)
            
            # Use Google Speech Recognition API
            text = self.recognizer.recognize_google(audio)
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
        """
        Extract acoustic features using Librosa.
        
        MFCCs (Mel-Frequency Cepstral Coefficients):
        - Represents the non-linear perception of sound by human ears
        - Extracted using mel-scale frequency bands that mimic human hearing
        - Each MFCC captures different aspects of speech (formants, energy, etc.)
        - Used for detecting pronunciation differences
        
        Pitch (F0 - Fundamental Frequency):
        - The primary vibration frequency of the vocal cords
        - Helps detect prosody (intonation, stress patterns)
        - Abnormal pitch can indicate articulation problems
        
        Args:
            filename (str): Path to audio file
            
        Returns:
            tuple: (mfcc_stats, pitch_stats, duration)
        """
        try:
            # Load audio file
            y, sr = librosa.load(filename, sr=self.sample_rate)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Extract MFCCs (13-40 coefficients are typical)
            # n_mfcc=13: Extract 13 coefficients (good for speech analysis)
            # Each coefficient captures different frequency characteristics
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            
            # MFCC Statistics (for each of 13 coefficients):
            # Mean: Average energy in that frequency band
            # Std Dev: Variance/stability of that band
            # These variations help identify substitution vs omission errors
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            # Extract pitch using Piptrack algorithm
            # Piptrack: Robust pitch extraction method good for speech
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            
            # Get the most likely pitch contour
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:  # Only consider voiced frames (pitch > 0)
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
    
    def phonetic_comparison(self, target_word, transcribed_text):
        """
        Compare target word with transcribed text using multiple algorithms.
        
        Algorithms used:
        1. Levenshtein Distance: Edit distance (insertions, deletions, substitutions)
           - Used to detect substitution vs omission errors
           - Score: (max_len - distance) / max_len * 100
        
        2. Metaphone (optional): Phonetic algorithm
           - Encodes words based on phonetic sound
           - Better for accent and pronunciation variations
        
        Args:
            target_word (str): Expected word
            transcribed_text (str): Recognized speech
            
        Returns:
            tuple: (match_score, analysis_dict)
        """
        
        # If no transcription, return 0 score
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
        
        # Get first word from transcription
        first_word = transcribed_text.split()[0]
        
        # Method 1: Levenshtein Distance (edit distance)
        # Calculates minimum number of single-character edits needed
        distance = self.levenshtein_distance(target_word, first_word)
        max_len = max(len(target_word), len(first_word))
        levenshtein_score = ((max_len - distance) / max_len * 100) if max_len > 0 else 100
        
        # Method 2: Sequence Matcher (substring matching)
        ratio = SequenceMatcher(None, target_word, first_word).ratio()
        similarity_score = ratio * 100
        
        # Method 3: Metaphone (if available)
        metaphone_score = 0
        if METAPHONE_AVAILABLE:
            target_metaphone = doublemetaphone(target_word)[0] or doublemetaphone(target_word)[1]
            transcribed_metaphone = doublemetaphone(first_word)[0] or doublemetaphone(first_word)[1]
            
            if target_metaphone and transcribed_metaphone:
                metaphone_match = target_metaphone == transcribed_metaphone
                metaphone_score = 100 if metaphone_match else 30
        
        # Combine scores (weighted average)
        if METAPHONE_AVAILABLE:
            match_score = (levenshtein_score * 0.4 + similarity_score * 0.3 + metaphone_score * 0.3)
        else:
            match_score = (levenshtein_score * 0.5 + similarity_score * 0.5)
        
        # Determine error type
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
    def levenshtein_distance(s1, s2):
        """
        Calculate Levenshtein distance between two strings.
        
        This measures the minimum number of single-character edits
        (insertions, deletions, substitutions) needed to transform one
        string into another. Used to differentiate between:
        - SUBSTITUTION: Wrong phoneme (different character)
        - OMISSION: Missing phoneme (deletion)
        - INSERTION: Extra phoneme (insertion)
        
        Args:
            s1, s2 (str): Strings to compare
            
        Returns:
            int: Edit distance
        """
        if len(s1) < len(s2):
            return SpeechTherapyApp.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                # j+1 instead of j since previous_row and current_row are one character longer
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    @staticmethod
    def identify_error_type(target, transcribed, distance):
        """
        Identify the type of speech error.
        
        Classifications:
        - SUBSTITUTION: Wrong sound (char differs)
        - OMISSION: Missing sound (shorter word)
        - INSERTION: Extra sound (longer word)
        
        Args:
            target (str): Target word
            transcribed (str): Recognized word
            distance (int): Levenshtein distance
            
        Returns:
            tuple: (error_type, reason)
        """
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
        """
        Generate a comprehensive analysis report.
        
        Args:
            target (str): Target word
            transcribed (str): Transcribed text
            score (float): Overall match score
            analysis (dict): Phonetic analysis results
            mfcc (dict): MFCC statistics
            pitch (dict): Pitch statistics
            duration (float): Audio duration
            
        Returns:
            str: Formatted report
        """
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
"""
        
        # Add MFCC details
        report += "\n  Coefficient Statistics:\n"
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
        
        # Generate feedback based on score and error type
        if score >= 95:
            report += """
Status: ✅ EXCELLENT
Your pronunciation is near-perfect! Keep practicing to maintain consistency.
"""
        elif score >= 80:
            report += f"""
Status: 🟢 GOOD
Your pronunciation is mostly correct with minor issues.
"""
        elif score >= 60:
            report += f"""
Status: 🟡 FAIR
Your pronunciation needs improvement. Focus on the identified error.
"""
        else:
            report += f"""
Status: 🔴 NEEDS WORK
Significant pronunciation error detected. Practice the correct sound.
"""
        
        # Error-specific recommendations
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
    """Main entry point for the application."""
    root = tk.Tk()
    app = SpeechTherapyApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
