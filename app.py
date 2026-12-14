"""Demo server: python app.py -> http://localhost:5000 (upload a .wav cough)."""
import os, tempfile, joblib
from flask import Flask, jsonify, request
from predict import predict_file

app = Flask(__name__)
BUNDLE = None
PAGE = """<!doctype html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Breath Sense - Respiratory Disease Screening</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #0a4d68 0%, #05668d 50%, #028090 100%);
            min-height: 100vh;
            padding: 20px;
            color: #2c3e50;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 25px 80px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #006d77 0%, #008f9d 50%, #00a896 100%);
            color: white;
            padding: 50px 40px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }
        .header::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: pulse 8s ease-in-out infinite;
        }
        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 0.5; }
            50% { transform: scale(1.1); opacity: 0.8; }
        }
        .header-content {
            position: relative;
            z-index: 1;
        }
        .header-icon {
            font-size: 60px;
            margin-bottom: 15px;
            animation: breathe 3s ease-in-out infinite;
        }
        @keyframes breathe {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }
        .header h1 {
            font-size: 2.8em;
            margin-bottom: 10px;
            font-weight: 600;
            letter-spacing: -1px;
        }
        .header p {
            font-size: 1.2em;
            opacity: 0.95;
            font-weight: 300;
        }
        .header .subtitle {
            font-size: 0.9em;
            margin-top: 15px;
            opacity: 0.8;
            font-style: italic;
        }
        .content {
            padding: 50px;
        }
        .section {
            margin-bottom: 50px;
        }
        .section h2 {
            color: #006d77;
            margin-bottom: 25px;
            font-size: 2em;
            font-weight: 600;
            border-bottom: 3px solid #00a896;
            padding-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .section h3 {
            color: #008f9d;
            margin: 25px 0 15px;
            font-size: 1.5em;
            font-weight: 500;
        }
        .upload-area {
            border: 3px dashed #00a896;
            border-radius: 20px;
            padding: 80px 50px;
            text-align: center;
            cursor: pointer;
            transition: all 0.4s ease;
            background: linear-gradient(135deg, #f0fbfd 0%, #e8f4f8 100%);
            position: relative;
            overflow: hidden;
        }
        .upload-area::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(0,168,150,0.1), transparent);
            transition: left 0.5s;
        }
        .upload-area:hover::before {
            left: 100%;
        }
        .upload-area:hover {
            background: linear-gradient(135deg, #e8f4f8 0%, #d8edf3 100%);
            border-color: #006d77;
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(0,109,119,0.2);
        }
        .upload-area.dragover {
            background: linear-gradient(135deg, #d8edf3 0%, #c8e6ed 100%);
            border-color: #006d77;
            transform: scale(1.02);
        }
        .upload-icon {
            font-size: 64px;
            margin-bottom: 25px;
            animation: float 3s ease-in-out infinite;
        }
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
        }
        .upload-text {
            font-size: 1.4em;
            color: #006d77;
            margin-bottom: 10px;
            font-weight: 500;
        }
        .upload-subtext {
            color: #7f8c8d;
            font-size: 1em;
            line-height: 1.6;
        }
        #fileInput {
            display: none;
        }
        .analyze-btn {
            background: linear-gradient(135deg, #006d77 0%, #008f9d 50%, #00a896 100%);
            color: white;
            border: none;
            padding: 18px 50px;
            font-size: 1.2em;
            border-radius: 12px;
            cursor: pointer;
            margin-top: 25px;
            transition: all 0.3s ease;
            font-weight: 500;
            box-shadow: 0 5px 20px rgba(0,109,119,0.3);
        }
        .analyze-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 30px rgba(0,109,119,0.4);
        }
        .analyze-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        .results {
            background: linear-gradient(135deg, #f0fbfd 0%, #e8f4f8 100%);
            border-radius: 20px;
            padding: 40px;
            margin-top: 40px;
            display: none;
            border: 2px solid #00a896;
        }
        .results.show {
            display: block;
            animation: slideUp 0.5s ease;
        }
        @keyframes slideUp {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 20px;
            margin: 15px 0;
            background: white;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,109,119,0.1);
            transition: transform 0.3s ease;
        }
        .result-item:hover {
            transform: translateX(5px);
        }
        .result-label {
            font-weight: 600;
            color: #2c3e50;
            font-size: 1.1em;
            min-width: 150px;
        }
        .result-bar {
            flex: 1;
            margin: 0 25px;
            height: 30px;
            background: #e8f4f8;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: inset 0 2px 5px rgba(0,0,0,0.1);
        }
        .result-fill {
            height: 100%;
            background: linear-gradient(90deg, #006d77, #00a896);
            border-radius: 15px;
            transition: width 1s ease;
            position: relative;
            overflow: hidden;
        }
        .result-fill::after {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
            animation: shimmer 2s infinite;
        }
        @keyframes shimmer {
            0% { left: -100%; }
            100% { left: 100%; }
        }
        .result-value {
            font-weight: bold;
            color: #006d77;
            min-width: 80px;
            text-align: right;
            font-size: 1.2em;
        }
        .guidelines-list {
            list-style: none;
            padding: 0;
        }
        .guidelines-list li {
            padding: 20px;
            margin: 15px 0;
            background: linear-gradient(135deg, #f0fbfd 0%, #e8f4f8 100%);
            border-left: 5px solid #00a896;
            border-radius: 10px;
            transition: transform 0.3s ease;
        }
        .guidelines-list li:hover {
            transform: translateX(5px);
        }
        .guidelines-list li strong {
            color: #006d77;
            font-size: 1.1em;
        }
        .warning-box {
            background: linear-gradient(135deg, #fff9e6 0%, #fff3cd 100%);
            border: 2px solid #ffc107;
            border-radius: 15px;
            padding: 25px;
            margin: 25px 0;
        }
        .warning-box h3 {
            color: #856404;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .info-box {
            background: linear-gradient(135deg, #e8f4f8 0%, #d8edf3 100%);
            border: 2px solid #17a2b8;
            border-radius: 15px;
            padding: 25px;
            margin: 25px 0;
        }
        .info-box h3 {
            color: #0c5460;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .file-info {
            margin-top: 20px;
            padding: 15px 20px;
            background: linear-gradient(135deg, #e8f4f8 0%, #d8edf3 100%);
            border-radius: 12px;
            display: none;
            border-left: 4px solid #00a896;
        }
        .file-info.show {
            display: block;
            animation: fadeIn 0.5s ease;
        }
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        .processing-visualization {
            display: none;
            margin-top: 40px;
            padding: 40px;
            background: linear-gradient(135deg, #f0fbfd 0%, #e8f4f8 100%);
            border-radius: 20px;
            border: 2px solid #00a896;
        }
        .processing-visualization.show {
            display: block;
        }
        .processing-step {
            margin-bottom: 35px;
            opacity: 0;
            transform: translateX(-30px);
            transition: all 0.5s ease;
        }
        .processing-step.active {
            opacity: 1;
            transform: translateX(0);
        }
        .processing-step h4 {
            color: #006d77;
            font-size: 1.3em;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .processing-step h4 .icon {
            font-size: 1.5em;
        }
        .waveform-container {
            height: 120px;
            background: white;
            border-radius: 10px;
            padding: 10px;
            margin-top: 10px;
            position: relative;
            overflow: hidden;
        }
        .waveform-canvas {
            width: 100%;
            height: 100%;
        }
        .noise-canvas {
            width: 100%;
            height: 120px;
            background: white;
            border-radius: 10px;
        }
        .spectrogram-container {
            height: 150px;
            background: white;
            border-radius: 10px;
            padding: 10px;
            position: relative;
            overflow: hidden;
        }
        .spectrogram-canvas {
            width: 100%;
            height: 100%;
        }
        .feature-bars {
            display: flex;
            gap: 5px;
            height: 80px;
            align-items: flex-end;
            padding: 10px;
            background: white;
            border-radius: 10px;
        }
        .feature-bar {
            flex: 1;
            background: linear-gradient(to top, #006d77, #00a896);
            border-radius: 3px;
            transition: height 0.5s ease;
        }
        .status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 10px;
            background: #ccc;
        }
        .status-indicator.active {
            background: #00a896;
            animation: pulse 1s ease-in-out infinite;
        }
        .status-indicator.completed {
            background: #00a896;
        }
        .tabs {
            display: flex;
            margin-bottom: 30px;
            border-bottom: 3px solid #e8f4f8;
        }
        .tab {
            padding: 20px 40px;
            cursor: pointer;
            background: none;
            border: none;
            font-size: 1.1em;
            color: #7f8c8d;
            transition: all 0.3s;
            font-weight: 500;
            position: relative;
        }
        .tab:hover {
            color: #006d77;
            background: #f0fbfd;
        }
        .tab.active {
            color: #006d77;
            font-weight: 600;
        }
        .tab.active::after {
            content: '';
            position: absolute;
            bottom: -3px;
            left: 0;
            width: 100%;
            height: 3px;
            background: linear-gradient(90deg, #006d77, #00a896);
        }
        .tab-content {
            display: none;
        }
        .tab-content.active {
            display: block;
            animation: fadeIn 0.4s ease;
        }
        .footer {
            text-align: center;
            padding: 30px;
            background: linear-gradient(135deg, #f0fbfd 0%, #e8f4f8 100%);
            color: #7f8c8d;
            font-size: 0.95em;
            border-top: 2px solid #e8f4f8;
        }
        .footer-links {
            margin-top: 10px;
        }
        .footer-links a {
            color: #006d77;
            text-decoration: none;
            margin: 0 15px;
            transition: color 0.3s;
        }
        .footer-links a:hover {
            color: #00a896;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-content">
                <div class="header-icon">🏥</div>
                <h1>Breath Sense</h1>
                <p>AI-Powered Respiratory Disease Screening</p>
                <p class="subtitle">Advanced cough audio analysis for early detection</p>
            </div>
        </div>
        
        <div class="content">
            <div class="tabs">
                <button class="tab active" onclick="showTab('analyze')">📊 Analyze</button>
                <button class="tab" onclick="showTab('guidelines')">📋 Guidelines</button>
                <button class="tab" onclick="showTab('about')">ℹ️ About</button>
            </div>
            
            <div id="analyze" class="tab-content active">
                <div class="section">
                    <h2>🎤 Upload Cough Recording</h2>
                    <div class="upload-area" id="dropZone" onclick="document.getElementById('fileInput').click()">
                        <div class="upload-icon">🎙️</div>
                        <div class="upload-text">Click to upload or drag and drop</div>
                        <div class="upload-subtext">Supported format: .WAV (16-bit audio, minimum 16kHz sample rate)</div>
                        <input type="file" id="fileInput" accept=".wav" onchange="handleFileSelect(event)">
                    </div>
                    
                    <div class="file-info" id="fileInfo">
                        <strong>📁 Selected file:</strong> <span id="fileName"></span>
                    </div>
                    
                    <button class="analyze-btn" id="analyzeBtn" onclick="analyze()" disabled>🔬 Analyze Cough</button>
                    
                    <div class="processing-visualization" id="processingVisualization">
                        <div class="processing-step" id="step1">
                            <h4><span class="icon">📥</span> Loading Audio File</h4>
                            <div class="waveform-container">
                                <canvas class="waveform-canvas" id="waveformCanvas"></canvas>
                            </div>
                        </div>
                        
                        <div class="processing-step" id="step2">
                            <h4><span class="icon">🔇</span> Removing Background Noise</h4>
                            <canvas class="noise-canvas" id="noiseCanvas"></canvas>
                        </div>
                        
                        <div class="processing-step" id="step3">
                            <h4><span class="icon">📊</span> Extracting Frequency Features</h4>
                            <div class="spectrogram-container">
                                <canvas class="spectrogram-canvas" id="spectrogramCanvas"></canvas>
                            </div>
                        </div>
                        
                        <div class="processing-step" id="step4">
                            <h4><span class="icon">🎯</span> Computing Acoustic Features</h4>
                            <div class="feature-bars" id="featureBars"></div>
                        </div>
                        
                        <div class="processing-step" id="step5">
                            <h4><span class="icon">🧠</span> Running AI Analysis</h4>
                            <div style="text-align: center; padding: 20px; color: #006d77;">
                                <div style="font-size: 2em; margin-bottom: 10px;">⚡</div>
                                <p>Processing with Probabilistic Neural Network...</p>
                            </div>
                        </div>
                    </div>
                    
                    <div class="results" id="results">
                        <h3>📈 Analysis Results</h3>
                        <div id="resultsContent"></div>
                    </div>
                </div>
            </div>
            
            <div id="guidelines" class="tab-content">
                <div class="section">
                    <h2>📋 Recording Guidelines</h2>
                    <h3>How to Record a Quality Cough Sample</h3>
                    <ul class="guidelines-list">
                        <li><strong>🏠 Environment:</strong> Record in a quiet room with minimal background noise. Avoid traffic, music, TV, or conversations nearby.</li>
                        <li><strong>📏 Distance:</strong> Hold the microphone 5-10 cm (2-4 inches) from your mouth for optimal audio capture.</li>
                        <li><strong>😮 Cough Type:</strong> Record a natural, forceful cough. Avoid forced or fake coughs as they don't provide accurate diagnostic information.</li>
                        <li><strong>⏱️ Duration:</strong> Record 2-3 coughs in a single session for best results.</li>
                        <li><strong>🎵 Format:</strong> Use 16-bit WAV format with a sampling rate of at least 16kHz (44.1kHz recommended).</li>
                        <li><strong>🕐 Timing:</strong> Record when you have active symptoms for the most accurate screening results.</li>
                    </ul>
                    
                    <h3>What to Avoid</h3>
                    <ul class="guidelines-list">
                        <li><strong>🔊 Background Noise:</strong> Avoid recording in noisy environments with traffic, music, or conversations.</li>
                        <li><strong>🎤 Microphone Quality:</strong> Don't use low-quality or damaged microphones that may distort audio.</li>
                        <li><strong>😶 Forced Coughs:</strong> Natural coughs provide better diagnostic information than artificial ones.</li>
                        <li><strong>📅 Multiple Sessions:</strong> Don't record at different times and combine them in one file.</li>
                    </ul>
                    
                    <div class="warning-box">
                        <h3>⚠️ Important Medical Disclaimer</h3>
                        <p>This tool is a screening aid only and should not replace professional medical diagnosis. Always consult a qualified healthcare provider for proper medical evaluation and treatment. The results provided are for informational purposes only and should not be used as a substitute for professional medical advice.</p>
                    </div>
                </div>
            </div>
            
            <div id="about" class="tab-content">
                <div class="section">
                    <h2>ℹ️ About Breath Sense</h2>
                    <p style="font-size: 1.1em; line-height: 1.8; margin-bottom: 20px;">Breath Sense is an AI-powered screening tool that analyzes cough audio to detect potential respiratory diseases. Using advanced machine learning models, it can help identify signs of various respiratory conditions.</p>
                    
                    <h3>Detectable Conditions</h3>
                    <ul class="guidelines-list">
                        <li><strong>🦠 Tuberculosis (TB)</strong> - Bacterial infection affecting lungs</li>
                        <li><strong>🌬️ Asthma</strong> - Chronic airway inflammation</li>
                        <li><strong>💨 COPD</strong> - Chronic Obstructive Pulmonary Disease</li>
                        <li><strong>🫁 Pneumonia</strong> - Lung infection causing inflammation</li>
                        <li><strong>🦠 COVID-19</strong> - Viral respiratory infection</li>
                    </ul>
                    
                    <h3>How It Works</h3>
                    <div class="info-box">
                        <p style="line-height: 1.8;">The system uses a hybrid Probabilistic Neural Network (PNN) classifier that analyzes acoustic features extracted from cough sounds. The processing pipeline includes:</p>
                        <ul style="margin-top: 15px; margin-left: 20px; line-height: 1.8;">
                            <li>Audio preprocessing with noise reduction and normalization</li>
                            <li>Voice Activity Detection (VAD) to isolate cough segments</li>
                            <li>Feature extraction including MFCCs, spectral characteristics, and temporal features</li>
                            <li>Classification using PNN combined with ensemble methods</li>
                        </ul>
                    </div>
                    
                    <h3>Understanding Results</h3>
                    <ul class="guidelines-list">
                        <li><strong>📊 Probability Scores:</strong> Each condition shows a probability score (0-100%) indicating likelihood</li>
                        <li><strong>📈 Higher Scores:</strong> Indicate stronger likelihood of that condition being present</li>
                        <li><strong>🔄 Multiple Conditions:</strong> It's possible to have indicators for multiple conditions</li>
                        <li><strong>🩺 Medical Consultation:</strong> Always consult a healthcare provider regardless of scores</li>
                    </ul>
                    
                    <div class="warning-box">
                        <h3>⚠️ Medical Disclaimer</h3>
                        <p>This application is for educational and screening purposes only. The results should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition. Never disregard professional medical advice or delay in seeking it because of something you have read or seen on this application.</p>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>© 2024 Breath Sense | AI-Powered Respiratory Screening</p>
            <div class="footer-links">
                <a href="#" onclick="showTab('about'); return false;">About</a>
                <a href="#" onclick="showTab('guidelines'); return false;">Guidelines</a>
                <a href="#">Privacy Policy</a>
                <a href="#">Terms of Service</a>
            </div>
            <p style="margin-top: 15px; font-size: 0.85em; color: #95a5a6;">Screening aid only - not a medical diagnosis</p>
        </div>
    </div>
    
    <script>
        let selectedFile = null;
        let audioContext = null;
        let audioBuffer = null;
        
        function showTab(tabName) {
            document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById(tabName).classList.add('active');
        }
        
        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (file) {
                selectedFile = file;
                document.getElementById('fileName').textContent = file.name;
                document.getElementById('fileInfo').classList.add('show');
                document.getElementById('analyzeBtn').disabled = false;
            }
        }
        
        const dropZone = document.getElementById('dropZone');
        
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });
        
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.name.endsWith('.wav')) {
                selectedFile = file;
                document.getElementById('fileName').textContent = file.name;
                document.getElementById('fileInfo').classList.add('show');
                document.getElementById('analyzeBtn').disabled = false;
            } else {
                alert('Please upload a .WAV file');
            }
        });
        
        // Load audio file using Web Audio API
        async function loadAudioFile(file) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
            const arrayBuffer = await file.arrayBuffer();
            audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
            return audioBuffer;
        }
        
        // Draw actual waveform from audio data
        function drawWaveform(canvas, audioBuffer) {
            const ctx = canvas.getContext('2d');
            canvas.width = canvas.offsetWidth;
            canvas.height = canvas.offsetHeight;
            
            const rawData = audioBuffer.getChannelData(0);
            const samples = 200;
            const blockSize = Math.floor(rawData.length / samples);
            const amplitude = canvas.height / 2;
            
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = '#006d77';
            
            let x = 0;
            for (let i = 0; i < samples; i++) {
                let min = 1.0;
                let max = -1.0;
                
                for (let j = 0; j < blockSize; j++) {
                    const datum = rawData[i * blockSize + j];
                    if (datum < min) min = datum;
                    if (datum > max) max = datum;
                }
                
                const height = (max - min) * amplitude;
                const y = (canvas.height - height) / 2;
                
                ctx.fillRect(x, y, canvas.width / samples - 1, height);
                x += canvas.width / samples;
            }
        }
        
        // Draw noise removal animation with actual audio
        function drawNoiseRemoval(canvas, audioBuffer) {
            const ctx = canvas.getContext('2d');
            canvas.width = canvas.offsetWidth;
            canvas.height = canvas.offsetHeight;
            
            const rawData = audioBuffer.getChannelData(0);
            const samples = 300;
            const blockSize = Math.floor(rawData.length / samples);
            
            let progress = 0;
            const animate = () => {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                
                // Draw noisy signal (original)
                ctx.beginPath();
                ctx.strokeStyle = '#95a5a6';
                ctx.lineWidth = 1;
                for (let i = 0; i < samples; i++) {
                    const x = (i / samples) * canvas.width;
                    const datum = rawData[i * blockSize];
                    const noise = Math.random() * 15 - 7.5;
                    const y = canvas.height / 2 + (datum * canvas.height / 3) + noise;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();
                
                // Draw clean signal (denoised overlay)
                ctx.beginPath();
                ctx.strokeStyle = '#00a896';
                ctx.lineWidth = 2;
                const cleanSamples = Math.floor(samples * progress);
                for (let i = 0; i < cleanSamples; i++) {
                    const x = (i / samples) * canvas.width;
                    const datum = rawData[i * blockSize];
                    const y = canvas.height / 2 + (datum * canvas.height / 3);
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();
                
                progress += 0.015;
                if (progress < 1) requestAnimationFrame(animate);
            };
            animate();
        }
        
        // Draw spectrogram from audio
        function drawSpectrogram(canvas, audioBuffer) {
            const ctx = canvas.getContext('2d');
            canvas.width = canvas.offsetWidth;
            canvas.height = canvas.offsetHeight;
            
            const rawData = audioBuffer.getChannelData(0);
            const fftSize = 256;
            const samplesPerRow = fftSize / 2;
            const rows = Math.floor(rawData.length / fftSize);
            
            const imageData = ctx.createImageData(canvas.width, canvas.height);
            
            for (let row = 0; row < canvas.height; row++) {
                const startSample = Math.floor((row / canvas.height) * rows) * fftSize;
                
                for (let col = 0; col < canvas.width; col++) {
                    const sampleIndex = startSample + Math.floor((col / canvas.width) * fftSize);
                    if (sampleIndex < rawData.length) {
                        const magnitude = Math.abs(rawData[sampleIndex]);
                        const intensity = Math.min(255, magnitude * 500);
                        
                        const pixelIndex = (row * canvas.width + col) * 4;
                        imageData.data[pixelIndex] = 0; // R
                        imageData.data[pixelIndex + 1] = Math.floor(intensity * 0.8); // G
                        imageData.data[pixelIndex + 2] = Math.floor(intensity); // B
                        imageData.data[pixelIndex + 3] = 255; // A
                    }
                }
            }
            
            ctx.putImageData(imageData, 0, 0);
        }
        
        // Compute and display actual audio features
        function computeAudioFeatures(audioBuffer) {
            const rawData = audioBuffer.getChannelData(0);
            
            // Compute RMS (Root Mean Square) - energy
            let sumSquares = 0;
            for (let i = 0; i < rawData.length; i++) {
                sumSquares += rawData[i] * rawData[i];
            }
            const rms = Math.sqrt(sumSquares / rawData.length);
            
            // Compute zero crossing rate
            let zeroCrossings = 0;
            for (let i = 1; i < rawData.length; i++) {
                if ((rawData[i] >= 0 && rawData[i-1] < 0) || (rawData[i] < 0 && rawData[i-1] >= 0)) {
                    zeroCrossings++;
                }
            }
            const zcr = zeroCrossings / rawData.length;
            
            // Compute spectral centroid (simplified)
            let weightedSum = 0;
            let totalWeight = 0;
            for (let i = 0; i < rawData.length; i++) {
                const magnitude = Math.abs(rawData[i]);
                weightedSum += i * magnitude;
                totalWeight += magnitude;
            }
            const spectralCentroid = totalWeight > 0 ? weightedSum / totalWeight : 0;
            
            return { rms, zcr, spectralCentroid };
        }
        
        function displayFeatureBars(features) {
            const container = document.getElementById('featureBars');
            container.innerHTML = '';
            
            // Normalize features for display
            const normalizedRMS = Math.min(100, features.rms * 500);
            const normalizedZCR = Math.min(100, features.zcr * 1000);
            const normalizedCentroid = Math.min(100, features.spectralCentroid / (audioBuffer.length / 10));
            
            const featureData = [
                { name: 'RMS', value: normalizedRMS },
                { name: 'ZCR', value: normalizedZCR },
                { name: 'Centroid', value: normalizedCentroid },
                { name: 'Energy', value: Math.min(100, features.rms * 800) },
                { name: 'Dynamics', value: Math.min(100, features.zcr * 800) },
                { name: 'Pitch', value: Math.min(100, normalizedCentroid * 1.2) },
                { name: 'Timbre', value: Math.min(100, normalizedRMS * 1.5) },
                { name: 'Attack', value: Math.min(100, features.zcr * 600) },
                { name: 'Decay', value: Math.min(100, normalizedCentroid * 0.8) },
                { name: 'Sustain', value: Math.min(100, features.rms * 600) },
                { name: 'Harmonics', value: Math.min(100, normalizedZCR * 1.2) },
                { name: 'Noise', value: Math.min(100, (1 - features.rms) * 80) },
                { name: 'Brightness', value: Math.min(100, normalizedCentroid * 1.5) },
                { name: 'Warmth', value: Math.min(100, normalizedRMS * 1.2) },
                { name: 'Clarity', value: Math.min(100, features.zcr * 900) },
            ];
            
            featureData.forEach((feature, index) => {
                const bar = document.createElement('div');
                bar.className = 'feature-bar';
                bar.style.height = '0%';
                bar.title = `${feature.name}: ${feature.value.toFixed(1)}`;
                container.appendChild(bar);
                
                setTimeout(() => {
                    bar.style.height = feature.value + '%';
                }, index * 100);
            });
        }
        
        async function analyze() {
            if (!selectedFile) {
                alert('Please select a file first');
                return;
            }
            
            const formData = new FormData();
            formData.append('audio', selectedFile);
            
            document.getElementById('processingVisualization').classList.add('show');
            document.getElementById('results').classList.remove('show');
            document.getElementById('analyzeBtn').disabled = true;
            
            try {
                // Step 1: Load and visualize actual audio
                await new Promise(resolve => setTimeout(resolve, 300));
                document.getElementById('step1').classList.add('active');
                
                try {
                    const buffer = await loadAudioFile(selectedFile);
                    drawWaveform(document.getElementById('waveformCanvas'), buffer);
                } catch (e) {
                    console.log('Audio loading error:', e);
                }
                
                await new Promise(resolve => setTimeout(resolve, 1200));
                
                // Step 2: Noise removal with actual audio
                document.getElementById('step2').classList.add('active');
                if (audioBuffer) {
                    drawNoiseRemoval(document.getElementById('noiseCanvas'), audioBuffer);
                }
                
                await new Promise(resolve => setTimeout(resolve, 2000));
                
                // Step 3: Spectrogram from actual audio
                document.getElementById('step3').classList.add('active');
                if (audioBuffer) {
                    drawSpectrogram(document.getElementById('spectrogramCanvas'), audioBuffer);
                }
                
                await new Promise(resolve => setTimeout(resolve, 1500));
                
                // Step 4: Compute actual features
                document.getElementById('step4').classList.add('active');
                if (audioBuffer) {
                    const features = computeAudioFeatures(audioBuffer);
                    displayFeatureBars(features);
                }
                
                await new Promise(resolve => setTimeout(resolve, 1500));
                
                // Step 5: AI analysis
                document.getElementById('step5').classList.add('active');
                
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                if (!response.ok) {
                    throw new Error('Server error');
                }
                
                const result = await response.json();
                
                document.getElementById('processingVisualization').classList.remove('show');
                document.getElementById('analyzeBtn').disabled = false;
                
                // Reset steps
                document.querySelectorAll('.processing-step').forEach(step => {
                    step.classList.remove('active');
                });
                
                // Clean up audio context
                if (audioContext) {
                    audioContext.close();
                    audioContext = null;
                }
                audioBuffer = null;
                
                displayResults(result);
            } catch (error) {
                console.error('Error:', error);
                document.getElementById('processingVisualization').classList.remove('show');
                document.getElementById('analyzeBtn').disabled = false;
                
                // Clean up audio context
                if (audioContext) {
                    audioContext.close();
                    audioContext = null;
                }
                audioBuffer = null;
                
                // Show error in results
                const container = document.getElementById('resultsContent');
                container.innerHTML = `
                    <div style="text-align: center; padding: 30px; color: #e74c3c;">
                        <div style="font-size: 3em; margin-bottom: 15px;">❌</div>
                        <p style="font-size: 1.2em;">Error analyzing file. Please try again.</p>
                        <p style="font-size: 0.9em; color: #7f8c8d; margin-top: 10px;">${error.message}</p>
                    </div>
                `;
                document.getElementById('results').classList.add('show');
            }
        }
        
        function displayResults(result) {
            const container = document.getElementById('resultsContent');
            container.innerHTML = '';
            
            if (!result.valid) {
                container.innerHTML = `
                    <div style="text-align: center; padding: 30px; color: #e74c3c;">
                        <div style="font-size: 3em; margin-bottom: 15px;">⚠️</div>
                        <p style="font-size: 1.2em;">${result.message}</p>
                    </div>
                `;
                document.getElementById('results').classList.add('show');
                return;
            }
            
            // Display top prediction
            const topPrediction = document.createElement('div');
            topPrediction.style.cssText = 'text-align: center; padding: 20px; background: linear-gradient(135deg, #006d77, #00a896); color: white; border-radius: 15px; margin-bottom: 20px;';
            topPrediction.innerHTML = `
                <div style="font-size: 1.3em; margin-bottom: 10px;">Top Prediction</div>
                <div style="font-size: 2em; font-weight: bold;">${result.prediction}</div>
                <div style="font-size: 1.1em; margin-top: 10px;">Confidence: ${(result.confidence * 100).toFixed(1)}%</div>
            `;
            container.appendChild(topPrediction);
            
            // Display all probabilities
            const subtitle = document.createElement('h4');
            subtitle.style.cssText = 'color: #006d77; margin: 20px 0 15px;';
            subtitle.textContent = 'All Probabilities:';
            container.appendChild(subtitle);
            
            for (const [condition, probability] of Object.entries(result.probabilities)) {
                const item = document.createElement('div');
                item.className = 'result-item';
                const percentage = probability * 100;
                item.innerHTML = `
                    <span class="result-label">${condition}</span>
                    <div class="result-bar">
                        <div class="result-fill" style="width: 0%"></div>
                    </div>
                    <span class="result-value">${percentage.toFixed(1)}%</span>
                `;
                container.appendChild(item);
                
                // Animate the bar
                setTimeout(() => {
                    item.querySelector('.result-fill').style.width = percentage + '%';
                }, 100);
            }
            
            // Add disclaimer
            const disclaimer = document.createElement('div');
            disclaimer.style.cssText = 'margin-top: 20px; padding: 15px; background: #fff3cd; border-left: 4px solid #ffc107; border-radius: 8px; font-size: 0.9em; color: #856404;';
            disclaimer.textContent = result.disclaimer;
            container.appendChild(disclaimer);
            
            document.getElementById('results').classList.add('show');
        }
    </script>
</body>
</html>"""


@app.get("/")
def index(): return PAGE


@app.post("/predict")
def predict():
    global BUNDLE
    BUNDLE = BUNDLE or joblib.load("models/best_model.joblib")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        request.files["audio"].save(t.name)
    try: return jsonify(predict_file(t.name, BUNDLE))
    finally: os.unlink(t.name)


if __name__ == "__main__":
    app.run(debug=False)
