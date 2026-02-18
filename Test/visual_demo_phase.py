import numpy as np
import scipy.signal as signal
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DSP')))
from spectral_phase_shaper import SpectralPhaseWall

# --- 2. GENERADOR DE SEÑAL DE PRUEBA ---
def generate_toxic_signal(sr=44100, duration=1.0):
    t = np.linspace(0, duration, int(sr * duration))
    
    # A. BAJOS (60Hz): Fase Invertida (180 grados) -> ¡PROBLEMA GRAVE!
    # Esto debería sonar mudo en un móvil o cancelarse en vinilo.
    bass_L = 0.5 * np.sin(2 * np.pi * 60 * t)
    bass_R = 0.5 * np.sin(2 * np.pi * 60 * t + np.pi) # +180 deg shift
    
    # B. MEDIOS (500Hz): Fase Ancha (120 grados) -> Problema leve
    mid_L = 0.3 * np.sin(2 * np.pi * 500 * t)
    mid_R = 0.3 * np.sin(2 * np.pi * 500 * t + (2*np.pi/3)) # +120 deg shift
    
    # C. AGUDOS (5000Hz): Fase Estéreo (90 grados) -> Correcto
    high_L = 0.1 * np.sin(2 * np.pi * 5000 * t)
    high_R = 0.1 * np.sin(2 * np.pi * 5000 * t + (np.pi/2)) # +90 deg shift

    # Mezcla final
    L = bass_L + mid_L + high_L
    R = bass_R + mid_R + high_R
    
    return np.vstack((L, R)).T, t

# --- 3. EJECUCIÓN Y VISUALIZACIÓN ---
def run_demo():
    print("Generando señal tóxica (Bajos invertidos 180°)...")
    sr = 44100
    input_audio, t = generate_toxic_signal(sr)

    print("Procesando con Spectral Phase Wall...")
    # Usamos n_fft=2048 y hop_length=512 para coincidir con el demo
    dsp = SpectralPhaseWall(sr=sr, n_fft=2048, hop_length=512)
    output_audio, freqs, original_phase, limit_curve = dsp.process_memory(input_audio)

    print("Generando reporte visual...")

    # Gráficos
    plt.figure(figsize=(14, 10))
    plt.style.use('dark_background')

    # A. Waveform Zoom (Bajos)
    plt.subplot(3, 2, 1)
    plt.title("Input Waveform (Low Freq Zoom)\n¡Nota que están opuestas!")
    zoom_slice = slice(0, 1000) # Ver solo unos ms
    plt.plot(t[zoom_slice], input_audio[zoom_slice, 0], 'cyan', label="L", alpha=0.7)
    plt.plot(t[zoom_slice], input_audio[zoom_slice, 1], 'magenta', label="R", alpha=0.7)
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.1)

    plt.subplot(3, 2, 2)
    plt.title("Output Waveform (Low Freq Zoom)\n¡Corregido y Alineado!")
    plt.plot(t[zoom_slice], output_audio[zoom_slice, 0], 'cyan', label="L", alpha=0.7)
    plt.plot(t[zoom_slice], output_audio[zoom_slice, 1], 'lime', label="R Fixed", alpha=0.7) # Verde es éxito
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.1)

    # B. Goniómetro (Lissajous)
    plt.subplot(3, 2, 3)
    plt.title("Goniometer INPUT (Bass Area)\nCírculo ancho = Mala fase")
    plt.scatter(input_audio[zoom_slice, 0], input_audio[zoom_slice, 1], c='red', s=1, alpha=0.5)
    plt.xlim(-1, 1); plt.ylim(-1, 1)
    plt.xlabel("Left"); plt.ylabel("Right"); plt.grid(True, alpha=0.1)

    plt.subplot(3, 2, 4)
    plt.title("Goniometer OUTPUT (Bass Area)\nLínea estrecha = Fase Sólida")
    plt.scatter(output_audio[zoom_slice, 0], output_audio[zoom_slice, 1], c='lime', s=1, alpha=0.5)
    plt.xlim(-1, 1); plt.ylim(-1, 1)
    plt.xlabel("Left"); plt.ylabel("Right"); plt.grid(True, alpha=0.1)

    # C. Análisis Espectral de Fase
    plt.subplot(3, 1, 3)
    plt.title("The Phase Wall Analysis")
    # Promedio de fase original
    avg_phase_diff = np.mean(np.abs(original_phase), axis=1)
    plt.plot(freqs, avg_phase_diff, 'red', label="Fase Original (Tóxica)", linewidth=1.5)
    plt.plot(freqs, limit_curve, 'white', linestyle='--', label="El Muro (Límite DSP)", linewidth=2.5)
    plt.fill_between(freqs, limit_curve, np.pi, color='red', alpha=0.1, label="Zona Prohibida")
    plt.fill_between(freqs, 0, limit_curve, color='green', alpha=0.1, label="Zona Segura")

    plt.xscale('log') 
    plt.xlim(20, 20000)
    plt.xlabel("Frecuencia (Hz)"); plt.ylabel("Diferencia de Fase (Radianes)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.1)

    plt.tight_layout()
    # Guardar en lugar de mostrar para que el usuario pueda verlo como artefacto si fuera necesario
    # o simplemente para validar que corre.
    plt.savefig("phase_wall_report.png")
    print("Reporte visual guardado como 'phase_wall_report.png'.")
    plt.show()

if __name__ == "__main__":
    run_demo()
