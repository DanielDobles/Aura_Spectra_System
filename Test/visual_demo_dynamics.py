import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Añadir el directorio DSP al path para poder importar los módulos
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'DSP')))

from audio_dynamics_restorer import AudioDynamicsRestorer

def generate_brickwalled_signal(sr=44100):
    """Genera una señal 'Suno' simulada: Bonita pero aplastada"""
    t = np.linspace(0, 0.2, int(sr*0.2)) # 200ms
    
    # Un "Bombo" sintético (Seno que baja de tono)
    freq_sweep = np.linspace(150, 40, len(t))
    kick = np.sin(2 * np.pi * freq_sweep * t) * np.exp(-t * 20)
    
    # Clipping duro (Brickwall Limiter) al 60%
    limit = 0.6
    clipped_kick = np.clip(kick, -limit, limit)
    
    return kick, clipped_kick, t

def run_demo():
    print("Simulando audio 'Suno' con Limitación Agresiva (Energy 10)...")
    sr = 44100
    original_clean, suno_style, t = generate_brickwalled_signal(sr)

    restorer = AudioDynamicsRestorer(sr)

    print("1. Aplicando De-Clipper (Interpolación Cúbica)...")
    # Usamos un umbral un poco menor al límite (0.59) para atrapar el borde
    restored_signal = restorer.declip_peaks(suno_style, threshold=0.59)

    print("2. Aplicando Transient Boost...")
    final_signal, gain_curve = restorer.spectral_transient_boost(restored_signal, sensitivity=1.5)

    # Gráficos
    plt.figure(figsize=(12, 10))
    plt.style.use('dark_background')

    # 1. Zoom al Pico Recortado
    plt.subplot(3, 1, 1)
    plt.title("Fase 1: El Problema (Brickwall Limiter)\nSuno 'aplasta' la onda (Energy 10)")
    zoom = slice(0, 500) 
    plt.plot(t[zoom], original_clean[zoom], 'white', linestyle='--', alpha=0.3, label="Original (Ideal)")
    plt.plot(t[zoom], suno_style[zoom], 'orange', linewidth=2, label="Audio Suno (Clipped)")
    plt.axhline(0.6, color='red', linestyle=':', alpha=0.5)
    plt.legend()
    plt.grid(True, alpha=0.1)

    # 2. Restauración (De-Clipper)
    plt.subplot(3, 1, 2)
    plt.title("Fase 2: De-Clipping Matemático (Restauración de Picos)\nLa línea azul reconstruye la cúspide perdida")
    plt.plot(t[zoom], suno_style[zoom], 'orange', alpha=0.3, label="Input Recortado")
    plt.plot(t[zoom], restored_signal[zoom], 'cyan', linewidth=1.5, label="Restaurado (Splines)")
    plt.legend()
    plt.grid(True, alpha=0.1)

    # 3. Expansión Dinámica
    plt.subplot(3, 1, 3)
    plt.title("Fase 3: Expansión de Transitorios (Micro-Boost)\nRecuperando el 'impacto' sonoro")
    plt.plot(t[zoom], restored_signal[zoom], 'cyan', alpha=0.3, label="Pre-Boost")
    plt.plot(t[zoom], final_signal[zoom], 'lime', linewidth=1.5, label="Final Dynamic Master")
    plt.plot(t[zoom], gain_curve[zoom]*0.6, 'magenta', linestyle=':', label="Curva de Ganancia") 
    plt.legend()
    plt.grid(True, alpha=0.1)

    plt.tight_layout()
    plt.savefig("dynamics_restoration_report.png")
    print("Reporte visual guardado como 'dynamics_restoration_report.png'.")
    plt.show()

if __name__ == "__main__":
    run_demo()
