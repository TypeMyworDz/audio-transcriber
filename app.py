from flask import Flask, request, render_template, jsonify
from transformers import pipeline
import os
import torch

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024  # 25MB limit
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load Whisper model with timestamps for long-form support
transcriber = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", return_timestamps=True, device=0 if torch.cuda.is_available() else -1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_file.filename)
    audio_file.save(file_path)
    
    try:
        result = transcriber(file_path)
        if 'text' in result:
            transcription = result['text']
        else:
            transcription = result.get('chunks', [{'text': 'Transcription failed'}])[0]['text']
        os.remove(file_path)
        return jsonify({'transcription': transcription})
    
    except Exception as e:
        os.remove(file_path)
        return jsonify({'error': str(e)}), 500

# Local run is commented out for deployment
# if __name__ == '__main__':
#     app.run(debug=True)
# For production (uncomment on Render if needed)
# if __name__ != '__main__':
#     import gunicorn
#     app.run()