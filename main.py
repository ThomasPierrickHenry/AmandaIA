"""
API REST pour le clonage de voix en français avec Coqui XTTS v2
Installation requise:
  pip install TTS flask flask-cors
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from pathlib import Path
from datetime import datetime
import torch
import os
import base64

# FIX POUR PYTORCH 2.6
try:
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
    from coqpit import Coqpit
    torch.serialization.add_safe_globals([XttsConfig, VoiceBpeTokenizer, Coqpit])
except ImportError as e:
    print(f"⚠️  Avertissement: {e}")

try:
    from TTS.api import TTS
except ImportError:
    print("❌ Erreur: TTS n'est pas installé")
    exit(1)

app = Flask(__name__)
CORS(app)

# Configuration
VOICE_SAMPLES_DIR = Path(r"E:\porno\amanda")
OUTPUT_DIR = Path(r"C:\Users\Tonton1\Desktop\XNXX")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
MAX_AUDIO_FILES = 30  # Nombre maximum de fichiers à conserver

# Variable globale pour le modèle (chargé une seule fois)
tts_model = None
voice_sample_path = None


def cleanup_old_files():
    """Supprime les anciens fichiers pour ne garder que les MAX_AUDIO_FILES plus récents"""
    wav_files = list(OUTPUT_DIR.glob("*.wav"))

    if len(wav_files) <= MAX_AUDIO_FILES:
        return

    # Trier par date de création (du plus ancien au plus récent)
    wav_files.sort(key=lambda f: f.stat().st_ctime)

    # Supprimer les plus anciens
    files_to_delete = wav_files[:len(wav_files) - MAX_AUDIO_FILES]

    for file_path in files_to_delete:
        try:
            file_path.unlink()
            print(f"🗑️  Fichier ancien supprimé: {file_path.name}")
        except Exception as e:
            print(f"⚠️  Erreur lors de la suppression de {file_path.name}: {e}")


def initialize_model():
    """Initialise le modèle XTTS v2 (appelé au démarrage)"""
    global tts_model, voice_sample_path

    if tts_model is not None:
        return True

    print("\n🤖 Initialisation de XTTS v2...")

    # Charger l'échantillon vocal
    wav_files = list(VOICE_SAMPLES_DIR.glob("*.wav"))
    if not wav_files:
        print(f"❌ Aucun fichier .wav trouvé dans {VOICE_SAMPLES_DIR}")
        return False

    voice_sample_path = str(wav_files[0])
    print(f"✓ Échantillon vocal: {wav_files[0].name}")

    # Charger le modèle
    try:
        original_load = torch.load
        def patched_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_load(*args, **kwargs)

        torch.load = patched_load
        tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        torch.load = original_load

        if torch.cuda.is_available():
            tts_model.to("cuda")
            print("✓ Modèle chargé (GPU activé)")
        else:
            print("✓ Modèle chargé (CPU)")

        return True
    except Exception as e:
        torch.load = original_load
        print(f"❌ Erreur: {e}")
        return False


@app.route('/health', methods=['GET'])
def health_check():
    """Vérifie l'état de l'API"""
    return jsonify({
        'status': 'ok',
        'model_loaded': tts_model is not None,
        'gpu_available': torch.cuda.is_available()
    })


@app.route('/voices', methods=['GET'])
def list_voices():
    """Liste les échantillons vocaux disponibles"""
    wav_files = list(VOICE_SAMPLES_DIR.glob("*.wav"))
    return jsonify({
        'voice_samples': [f.name for f in wav_files],
        'count': len(wav_files)
    })


@app.route('/generate', methods=['POST'])
def generate_audio():
    """
    Génère un audio à partir de texte avec clonage de voix

    Body JSON:
    {
        "text": "Texte à synthétiser",
        "speed": 1.0,  // optionnel (0.5 à 2.0)
        "output_name": "mon_fichier"  // optionnel
    }

    Returns:
        JSON avec le chemin du fichier ou l'audio en base64
    """
    if tts_model is None:
        return jsonify({'error': 'Modèle non initialisé'}), 500

    data = request.get_json()

    if not data or 'text' not in data:
        return jsonify({'error': 'Le champ "text" est requis'}), 400

    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Le texte ne peut pas être vide'}), 400

    speed = float(data.get('speed', 1.0))
    speed = max(0.5, min(2.0, speed))

    output_name = data.get('output_name', None)
    if output_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = f"generation_{timestamp}.wav"
    elif not output_name.endswith('.wav'):
        output_name += '.wav'

    output_path = OUTPUT_DIR / output_name

    try:
        print(f"📝 Génération: {text[:50]}...")

        tts_model.tts_to_file(
            text=text,
            speaker_wav=voice_sample_path,
            language="fr",
            file_path=str(output_path),
            speed=speed
        )

        # Nettoyer les anciens fichiers après chaque génération
        cleanup_old_files()

        size_mb = output_path.stat().st_size / (1024 * 1024)

        # Option: retourner en base64 si demandé
        return_base64 = data.get('return_base64', False)

        if return_base64:
            with open(output_path, 'rb') as f:
                audio_b64 = base64.b64encode(f.read()).decode('utf-8')

            return jsonify({
                'success': True,
                'file_name': output_name,
                'file_path': str(output_path),
                'size_mb': round(size_mb, 2),
                'audio_base64': audio_b64
            })
        else:
            return jsonify({
                'success': True,
                'file_name': output_name,
                'file_path': str(output_path),
                'size_mb': round(size_mb, 2),
                'download_url': f'/download/{output_name}'
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    """Télécharge un fichier audio généré"""
    file_path = OUTPUT_DIR / filename

    if not file_path.exists():
        return jsonify({'error': 'Fichier introuvable'}), 404

    return send_file(file_path, mimetype='audio/wav', as_attachment=True)


@app.route('/files', methods=['GET'])
def list_files():
    """Liste tous les fichiers générés"""
    files = list(OUTPUT_DIR.glob("*.wav"))

    file_list = []
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        file_list.append({
            'name': f.name,
            'size_mb': round(size_mb, 2),
            'created': datetime.fromtimestamp(f.stat().st_ctime).isoformat(),
            'download_url': f'/download/{f.name}'
        })

    return jsonify({
        'files': sorted(file_list, key=lambda x: x['created'], reverse=True),
        'count': len(file_list),
        'max_files': MAX_AUDIO_FILES
    })


@app.route('/delete/<filename>', methods=['DELETE'])
def delete_file(filename):
    """Supprime un fichier audio"""
    file_path = OUTPUT_DIR / filename

    if not file_path.exists():
        return jsonify({'error': 'Fichier introuvable'}), 404

    try:
        file_path.unlink()
        return jsonify({'success': True, 'message': f'{filename} supprimé'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 70)
    print("API REST - CLONAGE DE VOIX FRANÇAIS (XTTS v2)")
    print("=" * 70)

    # Initialiser le modèle au démarrage
    if not initialize_model():
        print("\n❌ Impossible de démarrer l'API sans modèle")
        exit(1)

    print("\n✅ API prête!")
    print("\n📡 Endpoints disponibles:")
    print("  GET  /health          - État de l'API")
    print("  GET  /voices          - Liste des voix")
    print("  POST /generate        - Générer un audio")
    print("  GET  /download/<file> - Télécharger un fichier")
    print("  GET  /files           - Liste des fichiers")
    print("  DELETE /delete/<file> - Supprimer un fichier")
    print("\n" + "=" * 70)

    # Lancer le serveur
    app.run(host='0.0.0.0', port=5000, debug=False)