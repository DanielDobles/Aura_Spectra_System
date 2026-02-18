import numpy as np
import soundfile as sf
import os
import sys

# Agregar directorios al path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'DSP')))

from sweet_ghost_engine import SunoPopMaximizer

def load_audio(file_path):
    """Carga audio manejando MP3 si librosa está disponible."""
    try:
        data, sr = sf.read(file_path)
        return data, sr
    except Exception as e:
        if file_path.endswith('.mp3'):
            import librosa
            data, sr = librosa.load(file_path, sr=None, mono=False)
            return data.T, sr
        else:
            raise e

def process_master_definitive(input_path, output_path, intensity="High"):
    print(f"\n--- INICIANDO PIPELINE DEFINITIVO: SWEET GHOST MASTERING ---")
    print(f"Input: {input_path}")
    
    # 1. Cargar
    data, sr = load_audio(input_path)
    
    # 2. Maximizar con SweetGhostEngine
    maximizer = SunoPopMaximizer()
    # Usamos bloques de tiempo si el archivo es muy largo (> 5 min)
    # Por ahora directo, el Ghost Clipper es ligero en memoria.
    mastered, _ = maximizer.make_it_pop(data, sr, intensity=intensity)
    
    # 3. Exportar
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, mastered, sr)
    print(f"DONE - Hit Pop Generado: {output_path}")
    return mastered, sr

if __name__ == "__main__":
    # Prueba con Kolyada
    input_song = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Samples\Kolyada.wav"
    output_song = r"c:\Users\armon\DEV_main\Aura_Spectral_System\data_set\Processed\Kolyada_POP_MAGIC.wav"
    
    if os.path.exists(input_song):
        process_master_definitive(input_song, output_song, intensity="High")
    else:
        print(f"Error: No se encuentra el archivo {input_song}")
