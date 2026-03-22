"""
Speech Therapy Analysis - Non-GUI Example
===========================================
This script demonstrates how to use the speech therapy analysis
functions programmatically without the GUI.

Useful for:
- Batch processing multiple recordings
- Integration with other applications
- Automated testing
- Server-side deployment
"""

import numpy as np
import librosa
import soundfile as sf
import speech_recognition as sr
from difflib import SequenceMatcher
import os


class SpeechAnalyzer:
    """Standalone speech analysis without GUI."""
    
    def __init__(self, sample_rate=16000):
        """Initialize the speech analyzer."""
        self.sample_rate = sample_rate
        self.recognizer = sr.Recognizer()
    
    def record_audio(self, duration=3, output_file="recorded_audio.wav"):
        """
        Record audio from microphone.
        
        Args:
            duration (int): Recording duration in seconds
            output_file (str): File to save recording
            
        Returns:
            tuple: (audio_data, sample_rate)
        """
        print(f"🎤 Recording for {duration} seconds... Speak now!")
        
        try:
            with sr.Microphone() as source:
                # Adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                
                # Record
                audio = self.recognizer.listen(source, timeout=duration+1, phrase_time_limit=duration)
                
                # Convert to numpy array
                audio_data = np.frombuffer(audio.get_raw_data(), np.int16).astype(np.float32) / 32768.0
                
                # Save to file
                sf.write(output_file, audio_data, self.sample_rate)
                print(f"✅ Audio saved to {output_file}")
                
                return audio_data, self.sample_rate
                
        except Exception as e:
            print(f"❌ Recording error: {e}")
            return None, None
    
    def transcribe_audio(self, audio_file):
        """
        Transcribe audio file using Google Speech Recognition.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            str: Transcribed text
        """
        try:
            with sr.AudioFile(audio_file) as source:
                audio = self.recognizer.record(source)
            
            text = self.recognizer.recognize_google(audio)
            print(f"🎙️  Transcribed: {text}")
            return text.lower()
            
        except sr.UnknownValueError:
            print("❌ Could not understand audio")
            return ""
        except Exception as e:
            print(f"❌ Transcription error: {e}")
            return ""
    
    def extract_mfcc(self, audio_file, n_mfcc=13):
        """
        Extract MFCC features from audio.
        
        Args:
            audio_file (str): Path to audio file
            n_mfcc (int): Number of MFCC coefficients
            
        Returns:
            dict: MFCC statistics
        """
        try:
            y, sr_loaded = librosa.load(audio_file, sr=self.sample_rate)
            
            # Extract MFCCs
            mfcc = librosa.feature.mfcc(y=y, sr=sr_loaded, n_mfcc=n_mfcc)
            
            # Calculate statistics
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            
            return {
                'means': mfcc_mean,
                'stds': mfcc_std,
                'raw': mfcc,
                'n_coeff': n_mfcc
            }
            
        except Exception as e:
            print(f"❌ MFCC extraction error: {e}")
            return None
    
    def extract_pitch(self, audio_file):
        """
        Extract pitch (fundamental frequency) from audio.
        
        Args:
            audio_file (str): Path to audio file
            
        Returns:
            dict: Pitch statistics
        """
        try:
            y, sr_loaded = librosa.load(audio_file, sr=self.sample_rate)
            
            # Extract pitch using Piptrack
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr_loaded)
            
            # Get pitch contour
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if pitch_values:
                return {
                    'mean': np.mean(pitch_values),
                    'std': np.std(pitch_values),
                    'min': np.min(pitch_values),
                    'max': np.max(pitch_values),
                    'values': pitch_values
                }
            else:
                return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'values': []}
                
        except Exception as e:
            print(f"❌ Pitch extraction error: {e}")
            return None
    
    @staticmethod
    def levenshtein_distance(s1, s2):
        """Calculate Levenshtein distance."""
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
    
    def compare_pronunciation(self, target_word, recorded_file):
        """
        Compare target word with recorded pronunciation.
        
        Args:
            target_word (str): Target word to practice
            recorded_file (str): Path to recorded audio file
            
        Returns:
            dict: Comparison results
        """
        target = target_word.lower()
        
        # Transcribe
        transcribed = self.transcribe_audio(recorded_file)
        if not transcribed:
            return None
        
        first_word = transcribed.split()[0]
        
        # Calculate distance
        distance = self.levenshtein_distance(target, first_word)
        max_len = max(len(target), len(first_word))
        levenshtein_score = ((max_len - distance) / max_len * 100) if max_len > 0 else 100
        
        # Sequence matcher
        similarity_score = SequenceMatcher(None, target, first_word).ratio() * 100
        
        # Combined score
        match_score = (levenshtein_score * 0.5 + similarity_score * 0.5)
        
        # Extract acoustics
        mfcc_data = self.extract_mfcc(recorded_file)
        pitch_data = self.extract_pitch(recorded_file)
        duration = librosa.get_duration(filename=recorded_file)
        
        return {
            'target': target,
            'transcribed': first_word,
            'match_score': round(match_score, 2),
            'levenshtein_distance': distance,
            'levenshtein_score': round(levenshtein_score, 2),
            'similarity_score': round(similarity_score, 2),
            'mfcc': mfcc_data,
            'pitch': pitch_data,
            'duration': duration
        }
    
    def print_report(self, results):
        """Print formatted analysis report."""
        if not results:
            print("❌ No results to display")
            return
        
        print("\n" + "="*70)
        print("SPEECH ANALYSIS REPORT")
        print("="*70)
        print(f"\nTarget Word:        {results['target'].upper()}")
        print(f"Transcribed:        {results['transcribed'].upper()}")
        print(f"Match Score:        {results['match_score']}%")
        print(f"Duration:           {results['duration']:.2f} seconds")
        
        print("\nPhonetic Scores:")
        print(f"  • Levenshtein:    {results['levenshtein_score']}%")
        print(f"  • Similarity:     {results['similarity_score']}%")
        print(f"  • Edit Distance:  {results['levenshtein_distance']}")
        
        if results['pitch']:
            print(f"\nPitch (F0):")
            print(f"  • Mean:           {results['pitch']['mean']:.1f} Hz")
            print(f"  • Std Dev:        {results['pitch']['std']:.1f} Hz")
            print(f"  • Range:          {results['pitch']['min']:.1f} - {results['pitch']['max']:.1f} Hz")
        
        if results['mfcc']:
            print(f"\nMFCC Coefficients (Mean values):")
            for i, mean_val in enumerate(results['mfcc']['means']):
                print(f"  • MFCC#{i:2d}:      {mean_val:7.2f}")
        
        print("\n" + "="*70)


def example_usage():
    """
    Example of how to use the SpeechAnalyzer class.
    """
    print("🎤 Speech Therapy Analysis - Non-GUI Example\n")
    
    analyzer = SpeechAnalyzer()
    
    # Example 1: Record and analyze
    print("Example 1: Record and Analyze")
    print("-" * 50)
    
    # Record audio
    audio_data, sr = analyzer.record_audio(duration=3, output_file="test_recording.wav")
    
    if audio_data is not None:
        # Analyze
        results = analyzer.compare_pronunciation("sophisticated", "test_recording.wav")
        
        if results:
            analyzer.print_report(results)
            
            # Save results to file
            with open("analysis_results.txt", "w") as f:
                f.write("SPEECH ANALYSIS RESULTS\n")
                f.write("="*50 + "\n")
                f.write(f"Target: {results['target']}\n")
                f.write(f"Match Score: {results['match_score']}%\n")
                f.write(f"Pitch Mean: {results['pitch']['mean']:.1f} Hz\n")
            
            print("\n✅ Results saved to analysis_results.txt")


def batch_analysis_example():
    """
    Example of analyzing multiple words.
    """
    analyzer = SpeechAnalyzer()
    
    words_to_practice = ["hello", "world", "python"]
    
    for word in words_to_practice:
        print(f"\nAnalyzing: {word}")
        print("-" * 50)
        
        # In real scenario, you'd have pre-recorded files
        # results = analyzer.compare_pronunciation(word, f"{word}_recording.wav")
        # analyzer.print_report(results)


def mfcc_visualization_example():
    """
    Example of visualizing MFCC data.
    Requires matplotlib: pip install matplotlib
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib: pip install matplotlib")
        return
    
    analyzer = SpeechAnalyzer()
    
    # Assuming you have a recording
    if os.path.exists("test_recording.wav"):
        mfcc = analyzer.extract_mfcc("test_recording.wav")
        
        if mfcc:
            # Plot MFCC
            plt.figure(figsize=(12, 4))
            
            # Time-frequency representation
            plt.subplot(1, 2, 1)
            plt.imshow(mfcc['raw'], aspect='auto', origin='lower')
            plt.colorbar(label='Magnitude')
            plt.title('MFCC Spectrogram')
            plt.ylabel('Coefficient')
            plt.xlabel('Time Frame')
            
            # Coefficient means
            plt.subplot(1, 2, 2)
            plt.bar(range(len(mfcc['means'])), mfcc['means'])
            plt.title('MFCC Mean Values')
            plt.xlabel('Coefficient')
            plt.ylabel('Mean Value')
            plt.grid(axis='y')
            
            plt.tight_layout()
            plt.savefig("mfcc_analysis.png", dpi=100)
            print("✅ MFCC visualization saved to mfcc_analysis.png")
            plt.show()


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════╗
║   Speech Therapy Analysis - Programmatic Examples        ║
╚═══════════════════════════════════════════════════════════╝

This script demonstrates non-GUI usage of the speech analyzer.

Options:
  1. Run example_usage() - Record and analyze
  2. Run batch_analysis_example() - Analyze multiple words
  3. Run mfcc_visualization_example() - Visualize MFCC data

Uncomment the function call below to run an example.
    """)
    
    # Uncomment to run examples:
    # example_usage()
    # batch_analysis_example()
    # mfcc_visualization_example()
    
    # Or create your own analysis:
    analyzer = SpeechAnalyzer()
    print("\n📝 Custom Usage Example:")
    print("="*50)
    print("""
    # Record audio
    audio_data, sr = analyzer.record_audio(duration=3)
    
    # Analyze pronunciation
    results = analyzer.compare_pronunciation("word", "audio_file.wav")
    
    # Print report
    analyzer.print_report(results)
    
    # Access individual metrics
    print(f"Score: {results['match_score']}%")
    print(f"Pitch: {results['pitch']['mean']} Hz")
    """)
