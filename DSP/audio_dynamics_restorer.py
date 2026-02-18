import numpy as np
import scipy.signal as signal
from scipy.interpolate import CubicSpline

class AudioDynamicsRestorer:
    """
    AudioDynamicsRestorer is designed to reverse the effects of aggressive 
    brickwall limiting (common in AI-generated audio like Suno).
    
    It uses Cubic Spline interpolation for de-clipping and energy derivative
    analysis for transient boosting.
    """
    def __init__(self, sr=44100):
        self.sr = sr

    def declip_peaks(self, audio, threshold=0.98, relaxation=3):
        """
        Uses Cubic Spline interpolation to reconstruct clipped peaks.
        
        threshold: Level where we consider clipping occurs (0.0 to 1.0).
        relaxation: Number of samples to take on each side of the clipped block as anchors.
        """
        # Copy to avoid modifying input
        restored = audio.copy()
        
        # Handle both mono and stereo
        if audio.ndim == 1:
            return self._declip_channel(audio, threshold, relaxation)
        else:
            for ch in range(audio.shape[1]):
                restored[:, ch] = self._declip_channel(audio[:, ch], threshold, relaxation)
            return restored

    def _declip_channel(self, channel, threshold, relaxation):
        n = len(channel)
        restored = channel.copy()
        
        # Detect clipped samples
        is_clipped = np.abs(channel) >= threshold
        
        if not np.any(is_clipped):
            return restored
            
        clipped_indices = np.where(is_clipped)[0]
        # Group consecutive indices
        groups = np.split(clipped_indices, np.where(np.diff(clipped_indices) != 1)[0] + 1)
        
        for group in groups:
            if len(group) == 0: continue
            
            # Context window
            start_idx = max(0, group[0] - relaxation)
            end_idx = min(n, group[-1] + relaxation + 1)
            
            full_range = np.arange(start_idx, end_idx)
            
            # Anchor points (not clipped)
            valid_mask = ~is_clipped[full_range]
            valid_x = full_range[valid_mask]
            valid_y = channel[valid_x]
            
            # Points to predict
            target_mask = is_clipped[full_range]
            target_x = full_range[target_mask]
            
            if len(valid_x) < 4: # Need at least 4 points for cubic spline
                continue
                
            try:
                # Natural cubic spline interpolation
                spline = CubicSpline(valid_x, valid_y, bc_type='natural')
                predicted_peaks = spline(target_x)
                restored[target_x] = predicted_peaks
            except:
                pass
                
        return restored

    def spectral_transient_boost(self, audio, sensitivity=1.5, tightness=4.0):
        """
        Detects fast energy changes (transients) and applies a micro-boost.
        
        sensitivity: Scaling factor for the boost (1.0 = no boost).
        tightness: Exponent for the mask (higher = shorter sustain/tighter boost).
        """
        if audio.ndim == 1:
            proc_audio, gain = self._boost_channel(audio, sensitivity, tightness)
            return proc_audio, gain
        else:
            restored = np.zeros_like(audio)
            gains = []
            for ch in range(audio.shape[1]):
                proc_ch, gain_ch = self._boost_channel(audio[:, ch], sensitivity, tightness)
                restored[:, ch] = proc_ch
                gains.append(gain_ch)
            return restored, np.mean(gains, axis=0)

    def _boost_channel(self, channel, sensitivity, tightness):
        # 1. Energy Envelope (5ms RMS)
        window_size = int(self.sr * 0.005)
        window = np.ones(window_size) / window_size
        energy = np.sqrt(signal.convolve(channel**2, window, mode='same'))
        
        # 2. Energy Flux (Derivative)
        energy_derivative = np.diff(energy, prepend=0)
        energy_derivative = np.maximum(0, energy_derivative) # Attacks only
        
        # 3. Dynamic Gain Curve
        max_deriv = np.max(energy_derivative)
        transient_mask = energy_derivative / (max_deriv + 1e-9)
        
        # Exponential curve for aggressive transient isolation
        # Using the tightness power to reduce sustain
        gain_curve = 1.0 + (transient_mask ** tightness) * (sensitivity - 1.0)
        
        return channel * gain_curve, gain_curve

if __name__ == "__main__":
    print("AudioDynamicsRestorer module ready.")
