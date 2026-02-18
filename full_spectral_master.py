import numpy as np
import soundfile as sf
import os
import sys
import matplotlib.pyplot as plt
import time

# Add DSP directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'DSP')))

from spectral_phase_shaper import SpectralPhaseWall
from audio_dynamics_restorer import AudioDynamicsRestorer

def load_audio(path):
    """
    Loads audio using soundfile (WAV/FLAC) with a fallback to librosa if needed for MP3.
    """
    try:
        data, sr = sf.read(path)
        return data, sr
    except Exception as e:
        print(f"Soundfile failed to load {path}: {e}")
        try:
            import librosa
            data, sr = librosa.load(path, sr=None, mono=False)
            # Librosa returns (channels, samples), we want (samples, channels)
            if data.ndim > 1:
                data = data.T
            return data, sr
        except ImportError:
            print("Librosa not found. Cannot load MP3 files without it.")
            raise e

def process_song(input_song, output_path):
    print(f"\n--- Starting Block-based Spectral Mastering ---")
    print(f"Input: {input_song}")
    
    # 1. Load Audio
    data, sr = load_audio(input_song)
    if data.ndim < 2:
        data = np.vstack((data, data)).T
    
    # 2. Setup Processors (with internal headroom)
    restorer = AudioDynamicsRestorer(sr=sr)
    shaper = SpectralPhaseWall(sr=sr, n_fft=2048, hop_length=512)
    
    # 3. Block Processing Configuration (60 seconds blocks)
    block_size_sec = 60
    block_samples = block_size_sec * sr
    total_samples = data.shape[0]
    
    # REDUCIR GANANCIA INICIAL PARA DAR "RESPIRO" A LOS PICOS (-3dB)
    data = data * 0.707
    
    processed_blocks = []
    
    for start in range(0, total_samples, block_samples):
        end = min(start + block_samples, total_samples)
        print(f"  Processing block: {start/sr:.1f}s to {end/sr:.1f}s...")
        
        block = data[start:end]
        
        # Dynamics: De-clip with a safe threshold
        # Usamos 0.95 del nuevo nivel escalado para detectar clips
        declipped = restorer.declip_peaks(block, threshold=0.95 * 0.707)
        
        # Transient Boost más conservador y con menos sustain (tightness=8)
        restored, _ = restorer.spectral_transient_boost(declipped, sensitivity=1.2, tightness=8.0)
        
        # Phase alignment
        final_block, _, _, _ = shaper.process_memory(restored)
        
        # Limitador suave de seguridad por bloque para evitar inter-sample peaks
        final_block = np.tanh(final_block) 
        
        processed_blocks.append(final_block)
        
    # 4. Concatenate
    final_audio = np.concatenate(processed_blocks, axis=0)
    
    # 5. Final Peak Normalization
    peak = np.max(np.abs(final_audio))
    if peak > 0:
        final_audio = final_audio / peak * 0.98
    
    # 6. Export
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, final_audio, sr)
    print(f"Success! Mastered file saved to: {output_path}")
    
    return final_audio, sr

if __name__ == "__main__":
    # Test with "Alatir_Kamen.mp3" or any available file
    input_song = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Samples\Kolyada.wav"
    output_song = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Processed\Kolyada_MASTERED.wav"
    
    if os.path.exists(input_song):
        process_song(input_song, output_song)
    else:
        print(f"File not found: {input_song}")
