import numpy as np
import soundfile as sf
import os
import sys
import matplotlib.pyplot as plt
import librosa

# Add DSP directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DSP')))
from spectral_phase_shaper import SpectralPhaseWall

def generate_report(input_path, output_path, report_name):
    print(f"Generating Comparison Report: {report_name}")
    
    # Load both
    y_in, sr_in = librosa.load(input_path, sr=None, mono=False)
    y_out, sr_out = librosa.load(output_path, sr=None, mono=False)
    
    if y_in.ndim > 1: y_in = y_in.T
    if y_out.ndim > 1: y_out = y_out.T
    
    # Trim to same length
    min_len = min(len(y_in), len(y_out))
    y_in = y_in[:min_len]
    y_out = y_out[:min_len]
    
    plt.figure(figsize=(15, 12))
    plt.style.use('dark_background')
    
    # 1. Waveform Comparison (Dynamics)
    plt.subplot(3, 2, 1)
    plt.title("Original Waveform (Limited/Clipped)")
    plt.plot(y_in[:, 0], 'orange', alpha=0.7)
    plt.grid(True, alpha=0.1)
    
    plt.subplot(3, 2, 2)
    plt.title("Mastered Waveform (Restored Dynamics)")
    plt.plot(y_out[:, 0], 'cyan', alpha=0.7)
    plt.grid(True, alpha=0.1)
    
    # 2. Phase Correlation (Goniometer) - Take a slice in the middle
    mid = min_len // 2
    slice_len = int(sr_in * 0.1) # 100ms
    s = slice(mid, mid + slice_len)
    
    plt.subplot(3, 2, 3)
    plt.title("Goniometer BEFORE")
    plt.scatter(y_in[s, 0], y_in[s, 1], c='red', s=1, alpha=0.3)
    plt.xlim(-1, 1); plt.ylim(-1, 1); plt.grid(True, alpha=0.1)
    
    plt.subplot(3, 2, 4)
    plt.title("Goniometer AFTER")
    plt.scatter(y_out[s, 0], y_out[s, 1], c='lime', s=1, alpha=0.3)
    plt.xlim(-1, 1); plt.ylim(-1, 1); plt.grid(True, alpha=0.1)
    
    # 3. Spectral Energy (Frequency Balance) - Use a 30s segment to save memory
    plt.subplot(3, 1, 3)
    plt.title("Spectral Energy Comparison (30s Representative Segment)")
    
    seg_start = mid - int(sr_in * 15)
    seg_end = mid + int(sr_in * 15)
    y_in_seg = y_in[seg_start:seg_end, 0]
    y_out_seg = y_out[seg_start:seg_end, 0]
    
    D_in = np.abs(librosa.stft(y_in_seg))
    D_out = np.abs(librosa.stft(y_out_seg))
    
    spec_in = librosa.amplitude_to_db(np.mean(D_in, axis=1), ref=np.max)
    spec_out = librosa.amplitude_to_db(np.mean(D_out, axis=1), ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr_in)
    
    plt.plot(freqs, spec_in, 'orange', label='Before (Limited)')
    plt.plot(freqs, spec_out, 'cyan', label='After (Mastered)')
    plt.xscale('log'); plt.xlim(20, 20000); plt.ylim(-80, 5)
    plt.legend(); plt.grid(True, which='both', alpha=0.1)
    
    plt.tight_layout()
    plt.savefig(report_name)
    print(f"Report saved: {report_name}")

if __name__ == "__main__":
    inf = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Samples\Kolyada.wav"
    outf = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Processed\Kolyada_POP_MAGIC.wav"
    if os.path.exists(outf):
        generate_report(inf, outf, "real_song_mastering_report.png")
    else:
        print("Processed file not found yet.")
