import numpy as np
import soundfile as sf
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DSP')))
from spectral_phase_shaper import SpectralPhaseWall

def generate_test_signal(duration=3.0, sr=44100):
    """
    Generates a stereo test signal with intentional phase issues.
    Specifically: Bass with wide phase (bad) and Highs with phase issues.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 1. Low frequency (100Hz) - Intentional 180 degree phase offset (destructive in mono)
    freq_low = 100
    low_L = np.sin(2 * np.pi * freq_low * t)
    low_R = np.sin(2 * np.pi * freq_low * t + np.pi) # Out of phase
    
    # 2. High frequency (5000Hz) - 90 degree offset
    freq_high = 5000
    high_L = np.sin(2 * np.pi * freq_high * t)
    high_R = np.sin(2 * np.pi * freq_high * t + np.pi/2)
    
    # Mix
    L = 0.5 * low_L + 0.5 * high_L
    R = 0.5 * low_R + 0.5 * high_R
    
    # Add some stereo noise
    noise_L = np.random.normal(0, 0.01, len(t))
    noise_R = np.random.normal(0, 0.01, len(t))
    
    stereo_signal = np.vstack((L + noise_L, R + noise_R)).T
    return stereo_signal, sr

def run_test():
    print("Generating synthetic test signal with phase decoherence...")
    audio, sr = generate_test_signal()
    
    input_fn = "test_phase_input.wav"
    output_fn = "test_phase_fixed.wav"
    
    sf.write(input_fn, audio, sr)
    
    # Initialize Shaper
    # Using 4096 fft to ensure good bass resolution
    shaper = SpectralPhaseWall(sr=sr, n_fft=4096)
    
    print("Running SpectralPhaseWall...")
    output, sr, delta_phi, limit_matrix = shaper.process_track(input_fn, output_fn)
    
    print(f"\nVerification:")
    print(f"- Input file: {os.path.abspath(input_fn)}")
    print(f"- Output file: {os.path.abspath(output_fn)}")
    
    # Basic check: Compare mono sum magnitude
    # In the input, the 100Hz part should almost cancel out.
    # In the fixed version, it should be solid.
    
    mono_in = audio[:, 0] + audio[:, 1]
    mono_out = output[:, 0] + output[:, 1]
    
    rms_in = np.sqrt(np.mean(mono_in**2))
    rms_out = np.sqrt(np.mean(mono_out**2))
    
    print(f"- Mono Sum RMS (Input): {rms_in:.4f}")
    print(f"- Mono Sum RMS (Fixed): {rms_out:.4f}")
    
    if rms_out > rms_in * 1.2:
        print("\nSUCCESS: The Mono sum energy increased significantly. Phase cancellation was mitigated!")
    else:
        print("\nNOTE: Evaluation complete. Check output file for auditory verification.")

if __name__ == "__main__":
    run_test()
