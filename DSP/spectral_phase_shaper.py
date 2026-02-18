import numpy as np
import scipy.signal as signal
from scipy.ndimage import gaussian_filter1d
import soundfile as sf
import matplotlib.pyplot as plt
import os

class SpectralPhaseWall:
    """
    SpectralPhaseWall implements a frequency-domain phase correction processor 
    designed to maintain stereo compatibility and coherence.
    
    It acts as a 'spectral containment wall', ensuring that low frequencies remain 
    centered (mono) and high frequencies stay within safe phase width limits.
    """
    def __init__(self, sr=44100, n_fft=2048, hop_length=512):
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop_length
        # Using a Hann window
        self.window = 'hann'
        
        # Sigma controls the inertia of phase correction.
        self.smoothing_sigma = 3.0 
        
        # Magnitude threshold (in dB) to avoid processing background noise
        self.mag_threshold_db = -80.0

    def create_width_profile(self, freqs):
        """
        Defines the phase width wall (limit) per frequency.
        
        - Bass (< 150Hz): Almost 0 radians (strict mono).
        - Transition: Linear interpolation.
        - Highs (> 2500Hz): Pi/2 radians (90 degrees).
        """
        width_profile = np.ones_like(freqs) * (np.pi / 2)
        
        bass_cutoff = 150 
        high_cutoff = 2500
        
        # Monofication for bass
        width_profile[freqs < bass_cutoff] = 0.05
        
        # Gradual transition for mids
        trans_mask = (freqs >= bass_cutoff) & (freqs < high_cutoff)
        if np.any(trans_mask):
            num_bins = np.sum(trans_mask)
            width_profile[trans_mask] = np.linspace(0.05, np.pi/2, num_bins)
        
        return width_profile

    def process_memory(self, audio_data):
        """
        Procesa un array numpy (samples, channels) directamente en memoria.
        Retorna: (output_audio, f, delta_phi, limit_curve)
        """
        y = audio_data.T  # (Channels, Samples)
        L, R = y[0], y[1]

        # 2. STFT
        f, t, Zxx_L = signal.stft(L, fs=self.sr, window=self.window, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        f, t, Zxx_R = signal.stft(R, fs=self.sr, window=self.window, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)

        # 3. Phase Analysis
        phi_L = np.angle(Zxx_L)
        phi_R = np.angle(Zxx_R)
        
        # Compute phase difference
        delta_phi = phi_L - phi_R
        
        # Normalize to [-pi, pi]
        delta_phi = (delta_phi + np.pi) % (2 * np.pi) - np.pi
        
        # 4. Magnitude Gating
        mag_L = np.abs(Zxx_L)
        mag_R = np.abs(Zxx_R)
        avg_mag = (mag_L + mag_R) / 2.0
        eps = 1e-10
        avg_mag_db = 20 * np.log10(avg_mag + eps)
        gate_mask = avg_mag_db > self.mag_threshold_db
        
        # 5. Define the "Phase Wall"
        limit_curve = self.create_width_profile(f)
        limit_matrix = limit_curve[:, np.newaxis]
        
        # 6. Calculate Correction
        abs_diff = np.abs(delta_phi)
        violation = np.maximum(0, abs_diff - limit_matrix)
        correction_needed = (violation * np.sign(delta_phi)) * gate_mask
        
        # 7. Symmetric Rotation
        rot_L = -correction_needed * 0.5
        rot_R = +correction_needed * 0.5
        
        # 8. Temporal Smoothing
        rot_L_smooth = gaussian_filter1d(rot_L, sigma=self.smoothing_sigma, axis=1)
        rot_R_smooth = gaussian_filter1d(rot_R, sigma=self.smoothing_sigma, axis=1)

        # 9. Apply Phase Rotation
        phasor_L = np.exp(1j * rot_L_smooth)
        phasor_R = np.exp(1j * rot_R_smooth)
        
        Zxx_L_new = Zxx_L * phasor_L
        Zxx_R_new = Zxx_R * phasor_R
        
        # 10. iSTFT Reconstruction
        _, new_L = signal.istft(Zxx_L_new, fs=self.sr, window=self.window, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        _, new_R = signal.istft(Zxx_R_new, fs=self.sr, window=self.window, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        
        # Ensure length consistency
        min_len = min(len(new_L), len(new_R), y.shape[1])
        output = np.vstack((new_L[:min_len], new_R[:min_len])).T
        
        return output, f, delta_phi, limit_curve

    def process_track(self, audio_path, output_path):
        """
        Processes a stereo audio file to correct spectral phase issues.
        """
        # 1. Load Audio
        y, samplerate = sf.read(audio_path)
        if y.ndim < 2:
            raise ValueError("Input audio must be stereo to perform phase correction.")
        
        # Update sampling rate if different from construction
        self.sr = samplerate
        
        # Use process_memory for the heavy lifting
        output, f, delta_phi, limit_curve = self.process_memory(y)
        
        # Normalization (Peak normalization to -0.1 dB if clipping)
        eps = 1e-10
        peak = np.max(np.abs(output))
        if peak > 1.0:
            output = output / (peak + eps) * 0.99
            
        sf.write(output_path, output, samplerate)
        
        print(f"Processed: {audio_path} -> {output_path}")
        return output, samplerate, delta_phi, limit_curve[:, np.newaxis]

    def plot_phase_report(self, delta_phi, limit_matrix, title="Phase Analysis"):
        """
        Visualizes the phase width before correction compared to the Wall limits.
        """
        plt.figure(figsize=(12, 6))
        
        # Mean absolute phase difference across time
        mean_phase_diff = np.mean(np.abs(delta_phi), axis=1)
        limit_curve = limit_matrix[:, 0]
        
        plt.plot(mean_phase_diff, label="Original Phase Width (Avg Over Time)", color='cyan', alpha=0.7)
        plt.plot(limit_curve, 'r--', label="The Phase Wall (Strict Limit)", linewidth=2)
        
        plt.fill_between(range(len(mean_phase_diff)), mean_phase_diff, limit_curve, 
                         where=(mean_phase_diff > limit_curve), color='red', alpha=0.3, label="Violation Area")
        
        plt.title(f"{title} - Spectral Phase Width Control")
        plt.xlabel("Frequency Bin")
        plt.ylabel("Phase Difference (Radians)")
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.style.use('dark_background') # Aesthetic choice for Pro DSP look
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage (commented out until a file is available)
    # shaper = SpectralPhaseWall(n_fft=4096)
    # shaper.process_track("input.wav", "output_corrected.wav")
    print("SpectralPhaseWall module ready.")
