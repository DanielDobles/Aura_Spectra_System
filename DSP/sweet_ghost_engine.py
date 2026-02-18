import numpy as np
import scipy.signal as signal
from scipy.ndimage import gaussian_filter1d
import soundfile as sf
import os

class SweetGhostEngine:
    """
    SweetGhostEngine v2.1 - Memory Optimized High Fidelity Mastering Engine
    Implemented with:
    1. Phase Wall: Frequency-domain phase stabilizer.
    2. Pop Sweetener: Harmonic generator with DC Block.
    3. Ghost Fold-Back: Block-based oversampled clipper with Anti-Aliasing and ISP protection.
    """
    def __init__(self, sr=44100, n_fft=4096):
        self.sr = sr
        self.n_fft = n_fft

    def apply_phase_wall(self, L, R):
        """Alineación de fase simétrica con perfil espectral."""
        hop_length = self.n_fft // 4
        # STFT
        f, t, Zxx_L = signal.stft(L, fs=self.sr, window='hann', nperseg=self.n_fft, noverlap=self.n_fft - hop_length)
        f, t, Zxx_R = signal.stft(R, fs=self.sr, window='hann', nperseg=self.n_fft, noverlap=self.n_fft - hop_length)
        
        # Diferencia de fase
        delta_phi = np.angle(Zxx_L) - np.angle(Zxx_R)
        delta_phi = (delta_phi + np.pi) % (2 * np.pi) - np.pi 
        
        # Perfil: Mono en bajos, abierto en agudos
        width_profile = np.clip(np.linspace(0.05, 1.5, len(f)), 0.05, np.pi/2)
        width_profile[f < 150] = 0.05
        
        limit_matrix = width_profile[:, np.newaxis]
        violation = np.maximum(0, np.abs(delta_phi) - limit_matrix)
        correction = violation * np.sign(delta_phi)
        
        # Suavizado temporal
        rot_L = gaussian_filter1d(-correction * 0.5, sigma=2.0, axis=1)
        rot_R = gaussian_filter1d(+correction * 0.5, sigma=2.0, axis=1)

        # iSTFT
        _, new_L = signal.istft(Zxx_L * np.exp(1j * rot_L), fs=self.sr, window='hann', nperseg=self.n_fft, noverlap=self.n_fft - hop_length)
        _, new_R = signal.istft(Zxx_R * np.exp(1j * rot_R), fs=self.sr, window='hann', nperseg=self.n_fft, noverlap=self.n_fft - hop_length)
        
        min_len = min(len(L), len(new_L))
        return new_L[:min_len], new_R[:min_len]

    def _sweeten_residue(self, residue, sr_internal):
        """Convierte la distorsión fea en Brillo Pop mediante armónicos pares."""
        # A. High Pass a 3kHz (solo el aire)
        sos = signal.butter(2, 3000, 'high', fs=sr_internal, output='sos')
        residue_high = signal.sosfilt(sos, residue, axis=0)
        
        # B. Generación de Armónicos (Sweet Saturation)
        # x + x^2 (Armónicos pares = calidez valvular)
        sweet_residue = residue_high + (residue_high ** 2) * 0.5
        
        # C. DC BLOCKER
        sweet_residue = sweet_residue - np.mean(sweet_residue, axis=0)
        
        # D. Softening
        return np.tanh(sweet_residue)

    def apply_pop_magic_clip(self, audio, drive_db=6.0, ceiling_db=-1.0, oversample=4):
        """Técnica: RIG MOD FOLD-BACK v2 con Anti-Aliasing."""
        drive = 10 ** (drive_db / 20)
        ceiling = 10 ** (ceiling_db / 20)
        sr_up = self.sr * oversample
        
        # PROCESAMIENTO POR BLOQUES (Evitar ArrayMemoryError en Oversampling)
        # Bloques de 10 segundos
        block_sec = 10
        block_size = int(self.sr * block_sec)
        total_samples = len(audio)
        
        processed_audio = []
        
        # Filtro Anti-Aliasing (Precalibrado)
        nyquist_original = self.sr / 2
        sos_aa = signal.butter(8, nyquist_original * 0.9, 'low', fs=sr_up, output='sos')
        
        for start in range(0, total_samples, block_size):
            end = min(start + block_size, total_samples)
            block = audio[start:end]
            n_block = len(block)
            
            # 0. OVERSAMPLING
            block_up = signal.resample(block, n_block * oversample)
            
            # 1. BOOST
            hot_signal = block_up * drive
            
            # 2. DETECCIÓN RIG MOD
            magnitude = np.abs(hot_signal)
            excess = np.maximum(0, magnitude - ceiling)
            excess_signal = excess * np.sign(hot_signal)
            
            # 3. EL CORTE MATEMÁTICO (Hard Clip)
            clean_clip = hot_signal - excess_signal
            
            # 4. EL HACK POP (Sweetening)
            ghost_sparkle = self._sweeten_residue(excess_signal, sr_up)
            
            # 5. INYECCIÓN INVERSA (Fold-Back)
            magic_mix = clean_clip + (ghost_sparkle * 0.3)
            
            # 6. ANTI-ALIASING FILTER
            filtered_mix = signal.sosfilt(sos_aa, magic_mix, axis=0)
            
            # 7. DOWNSAMPLING
            output_block = signal.resample(filtered_mix, n_block)
            
            processed_audio.append(output_block)
            
        final_output = np.concatenate(processed_audio, axis=0)
        
        # 8. FINAL CLAMP (ISP Protection)
        return np.clip(final_output, -ceiling, ceiling)

class SunoPopMaximizer:
    def __init__(self):
        self.engine = SweetGhostEngine()

    def make_it_pop(self, audio_data, sr, intensity="High"):
        """Procesa audio cargado en memoria."""
        if audio_data.ndim == 1: 
            audio_data = np.vstack((audio_data, audio_data)).T
        
        L, R = audio_data[:, 0], audio_data[:, 1]
        
        # Paso 1: Phase Wall
        print("   [Phase Wall] Estabilizando Fase...")
        L, R = self.engine.apply_phase_wall(L, R)
        stereo = np.vstack((L, R)).T
        
        # Configuración de Intensidad
        drive = 8.0 if intensity == "High" else 5.0
        
        # Paso 2: Sweet Ghost Clipper v2.1
        print(f"   [Ghost Clipper v2.1] Aplicando Pop Magic (Drive: +{drive}dB, Ceiling: -1.0dB)...")
        master = self.engine.apply_pop_magic_clip(stereo, drive_db=drive, ceiling_db=-1.0)
        
        return master, sr

if __name__ == "__main__":
    print("SweetGhostEngine v2.1 ready.")
