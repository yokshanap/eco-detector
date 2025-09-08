from flask import Flask, render_template, request
from model import predict
import os, json

app = Flask(__name__)  # looks for templates/ by default
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return json.dumps({"error":"No file uploaded"})
    file = request.files['file']
    if file.filename == '':
        return json.dumps({"error":"No file selected"})
    
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    results = predict(file_path)
    return json.dumps(results)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)




