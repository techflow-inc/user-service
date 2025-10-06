from flask import Flask, render_template, request, Response, stream_with_context, jsonify, send_file
from flask_pymongo import PyMongo
from datetime import datetime
from werkzeug.utils import secure_filename
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import os, json, requests, re, time, io, traceback
import logging
from logging.handlers import RotatingFileHandler
from bson import ObjectId

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# --- CONFIGURATION ---
app.config["MONGO_URI"] = os.environ.get("MONGO_URI", "mongodb://localhost:27017/unit_test_generator")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

mongo = PyMongo(app)

# Allowed upload types to be safe
ALLOWED_EXT = {".yaml", ".yml", ".json"}

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
handler = RotatingFileHandler('app.log', maxBytes=10000000, backupCount=5)
handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
))
logger.addHandler(handler)

# Initialize rate limiter
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# -------- Output Cleaner --------
def clean_ai_output(text: str) -> str:
    """Try to extract a JSON object or fenced code block from the model output."""
    if not text:
        return ""
    # If the model returned a JSON at the end
    m = re.search(r"(\{[\s\S]*\})\s*$", text.strip())
    if m:
        return m.group(1)
    # Fenced code blocks
    fence = re.search(r"```(?:json|groovy|java|yaml|yml|text)?\s*([\s\S]*?)\s*```", text)
    if fence:
        return fence.group(1).strip()
    return text.strip()

# -------- Helpers --------
def list_ollama_models():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        payload = r.json()
        # Ollama may return structure like {"models":[{"name":"..."}]}
        models = []
        if isinstance(payload, dict):
            for k in ("models", "tags"):
                if k in payload:
                    models = [m.get("name") if isinstance(m, dict) else m for m in payload.get(k, [])]
                    break
        return models
    except Exception:
        return []

# Get file extension based on language
def get_file_extension(language):
    language = language.lower()
    if "java" in language:
        return ".java"
    elif "groovy" in language:
        return ".groovy"
    elif "python" in language:
        return ".py"
    elif "javascript" in language or "typescript" in language:
        return ".js"
    elif "yaml" in language or "yml" in language:
        return ".yaml"
    else:
        return ".txt"


# Construct the model prompt depending on use-case
def build_prompt(language, framework, user_prompt, openapi_spec, java_class, usecase, requirements=""):
    file_ext = get_file_extension(language)

    if usecase == "openapi":
        prompt = (
            f"You are an expert QA engineer. Generate a complete end-to-end test suite using {language} and {framework} "
            "from the OpenAPI spec below. Produce multiple files where keys are file paths and values are the file contents. "
            "Organize tests by API endpoint/functionality with separate files for each major endpoint.\n\n"
            "Create a proper file structure with tests organized in directories like:\n"
            f"- tests/auth/AuthAPITests{file_ext}\n"
            f"- tests/users/UserAPITests{file_ext}\n"
            f"- tests/products/ProductAPITests{file_ext}\n"
            f"- tests/orders/OrderAPITests{file_ext}\n"
            f"- tests/payments/PaymentAPITests{file_ext}\n"
            f"- tests/reviews/ReviewAPITests{file_ext}\n\n"
        )
        if requirements:
            prompt += f"Additional requirements: {requirements}\n\n"
        prompt += f"{openapi_spec}\n\n"
        prompt += "Respond ONLY with a single JSON object where keys are file paths and values are code strings."
        return prompt

    elif usecase == "junit":
        prompt = (
            f"You are an expert {language} developer and test engineer. Generate comprehensive {framework} tests for the following {language} class. "
            "Include tests for all public methods, edge cases, and error conditions. "
            f"Produce a single file or multiple files as a JSON object mapping file paths to file contents. Use {file_ext} extension for files.\n\n"
        )
        if requirements:
            prompt += f"Additional requirements: {requirements}\n\n"
        prompt += f"{java_class}\n\n"
        prompt += "Include necessary imports and assume Maven-style package structure. Respond ONLY with JSON."
        return prompt

    else:  # freeform code
        prompt = (
            f"You are an expert {language} developer. Generate code according to the user's request using {language} "
            f"Respond ONLY with a JSON object where keys are file paths and values are code. Use {file_ext} extension for files."
        )
        if requirements:
            prompt += f"\n\nAdditional requirements: {requirements}"
        prompt += f"\n\nUser request:\n{user_prompt}"
        return prompt

# -------- Routes --------
@app.route("/")
def index():
    history = list(mongo.db.history.find().sort("timestamp", -1).limit(200))
    out = []
    for h in history:
        h["_id"] = str(h["_id"])
        # Create a better preview text
        if h.get("input_type") == "openapi":
            h["preview"] = f"OpenAPI → {h.get('framework', 'Tests')}"
        elif h.get("input_type") == "junit":
            h["preview"] = f"Java Class → {h.get('framework', 'Tests')}"
        else:
            h["preview"] = f"Freeform → {h.get('framework', 'Code')}"

        # Add timestamp if available
        if h.get("timestamp"):
            h["preview"] = f"{h['timestamp'].strftime('%Y-%m-%d %H:%M')} - {h['preview']}"
        out.append(h)
    return render_template("index.html", history=out)

@app.route("/ollama_models")
def ollama_models():
    return jsonify(list_ollama_models())

@app.route("/upload_yaml", methods=["POST"])
def upload_yaml():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file provided"}), 400
    filename = secure_filename(f.filename or "openapi.yaml")
    if not any(filename.endswith(ext) for ext in ALLOWED_EXT):
        return jsonify({"error": "Invalid file type"}), 400
    path = os.path.join(UPLOAD_DIR, filename)
    f.save(path)
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()
    except Exception:
        content = ""
    return jsonify({"path": path, "filename": filename, "content": content})
@app.route("/history/<id>", methods=["GET"])
def get_history(id):
    try:
        item = mongo.db.history.find_one({"_id": ObjectId(id)})
    except Exception:
        return jsonify({"error": "Invalid id"}), 400
    if item:
        item["_id"] = str(item["_id"])
        # make sure tests is a dict
        item["tests"] = item.get("tests") or {}
        return jsonify(item)
    return jsonify({"error": "Not found"}), 404

# Add new helper function for streaming
def stream_tokens(r):
    """Helper to properly stream tokens from Ollama response"""
    current_file = None
    current_content = ""
    
    def clean_code(text):
        """Clean up code content"""
        # Fix doubled characters in identifiers
        text = re.sub(r'([A-Za-z])\1+(?=[A-Z])', r'\1', text)  # Fix doubled chars before uppercase
        text = re.sub(r'([a-z])\1+(?=[a-z])', r'\1', text)     # Fix doubled lowercase chars
        
        # Clean up common syntax elements
        text = re.sub(r'\.{2,}', '.', text)         # Multiple dots
        text = re.sub(r':{2,}', ':', text)          # Multiple colons
        text = re.sub(r';{2,}', ';', text)          # Multiple semicolons
        text = re.sub(r'\s*\{\s*\{\s*', ' {\n', text)  # Fix double braces
        text = re.sub(r'\}\s*\}\s*', '}\n', text)   # Fix double closing braces
        
        # Fix whitespace and escapes
        text = text.replace('\\n', '\n')
        text = text.replace('\\t', '    ')
        text = text.replace('\\"', '"')
        
        # Fix common Java keywords
        text = re.sub(r'publicpublic', 'public', text)
        text = re.sub(r'classclass', 'class', text)
        text = re.sub(r'staticstatic', 'static', text)
        text = re.sub(r'voidvoid', 'void', text)
        text = re.sub(r'returnreturn', 'return', text)
        text = re.sub(r'assertassert', 'assert', text)
        text = re.sub(r'TestTest', 'Test', text)
        
        return text.strip()

    try:
        accumulated_json = ""
        
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
                
            try:
                data = json.loads(line)
                token = data.get("response", "")
                
                if token:
                    accumulated_json += token
                    
                    # Try to parse as complete JSON when we see a closing brace
                    if '}' in token:
                        try:
                            parsed = json.loads(accumulated_json)
                            # If successful parse, process each file
                            for file_path, content in parsed.items():
                                cleaned_content = clean_code(content)
                                yield f"event: file\ndata: {json.dumps({'path': file_path, 'content': cleaned_content})}\n\n"
                            accumulated_json = ""  # Reset after successful parse
                        except json.JSONDecodeError:
                            # Not complete JSON yet, continue accumulating
                            pass
                    
                    # Always stream the cleaned token
                    cleaned_token = clean_code(token)
                    if cleaned_token:
                        yield f"event: delta\ndata: {json.dumps({'content': cleaned_token})}\n\n"
                
            except json.JSONDecodeError:
                print(f"Failed to parse line: {line}")
                continue
                
    except Exception as e:
        print(f"Streaming error: {str(e)}")
        yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"

# Modify the generate-code route
@app.route("/generate-code", methods=["GET"])
def generate_code():
    # Get parameters from query string for SSE
    user_prompt = request.args.get("prompt", "").strip()
    language = request.args.get("language", "")
    framework = request.args.get("framework", "")
    ollama_model = request.args.get("ollama_model") or "llama3.1"
    openapi_spec = request.args.get("openapi_spec", "").strip()
    java_class = request.args.get("java_class", "").strip()
    requirements = request.args.get("requirements", "").strip()

    # Determine use case
    usecase = "freeform"
    if openapi_spec:
        usecase = "openapi"
    elif java_class:
        usecase = "junit"
    elif user_prompt.lower().startswith("generate junit"):
        usecase = "junit"

    if not user_prompt and not openapi_spec and not java_class:
        return jsonify({"error":"Provide a prompt, Java class, or OpenAPI spec"}), 400

    full_prompt = build_prompt(language, framework, user_prompt, openapi_spec, java_class, usecase, requirements)
     # SSE generator: yield partial data as model streams
    def sse():
        yield "event: start\ndata: {}\n\n"

        try:
            payload = {
                "model": ollama_model,
                "prompt": full_prompt,
                "stream": True
            }

            # Initialize response accumulator
            current_file = None
            accumulated_content = ""

            with requests.post(
                f"{OLLAMA_URL}/api/generate",
                json=payload,
                stream=True,
                timeout=600
            ) as r:
                r.raise_for_status()
                
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                        
                    try:
                        data = json.loads(line)
                        token = data.get("response", "")
                        
                        if token:
                            # Check if this is a file marker
                            file_match = re.search(r'"([^"]+\.(java|groovy|py|js|yaml|yml))"\s*:', token)
                            
                            if file_match:
                                # If we have accumulated content for a previous file, send it
                                if current_file and accumulated_content:
                                    yield f"event: file\ndata: {json.dumps({'path': current_file, 'content': accumulated_content})}\n\n"
                                
                                # Start new file
                                current_file = file_match.group(1)
                                accumulated_content = ""
                            else:
                                # Clean up the token
                                cleaned_token = token.strip('",').replace("\\n", "\n").replace("\\t", "    ")
                                accumulated_content += cleaned_token
                                
                                # Stream the token
                                yield f"event: delta\ndata: {json.dumps({'path': current_file, 'content': cleaned_token})}\n\n"
                    
                    except json.JSONDecodeError:
                        print(f"Failed to parse line: {line}")
                        continue

                # Send any remaining content
                if current_file and accumulated_content:
                    yield f"event: file\ndata: {json.dumps({'path': current_file, 'content': accumulated_content})}\n\n"

                # Save to history after successful generation
                try:
                    history_data = {
                        "code": openapi_spec or java_class or user_prompt,
                        "language": language,
                        "framework": framework,
                        "provider": "ollama",
                        "requirements": requirements,
                        "tests": {},
                        "timestamp": datetime.utcnow(),
                        "input_type": usecase
                    }
                    result = mongo.db.history.insert_one(history_data)
                    history_id = str(result.inserted_id)
                    yield f"event: history_id\ndata: {json.dumps({'history_id': history_id})}\n\n"
                except Exception as e:
                    print(f"Failed to save history: {e}")

        except Exception as e:
            tb = traceback.format_exc()
            yield f"event: error\ndata: {json.dumps({'message': str(e), 'trace': tb})}\n\n"

        yield "event: done\ndata: {}\n\n"

    return Response(
        stream_with_context(sse()),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream",
            "Connection": "keep-alive"
        }
    )

@app.route("/add-tests", methods=["GET"])
def add_tests():
    """Generate additional test cases based on existing code"""
    test_type = request.args.get("test_type", "")
    current_content = request.args.get("current_content", "")
    language = request.args.get("language", "Java")
    framework = request.args.get("framework", "JUnit")
    ollama_model = request.args.get("ollama_model") or "llama3.1"
    requirements = request.args.get("requirements", "")

    if not current_content:
        return jsonify({"error": "No existing code provided"}), 400

    prompt = f"""
    You are an expert test engineer. Generate additional {test_type} test cases for the following code.
    Focus only on adding new test cases that complement the existing ones.

    Existing code:
    {current_content}

    Language: {language}
    Framework: {framework}
    {f'Requirements: {requirements}' if requirements else ''}

    Respond with ONLY the additional test code that can be integrated with the existing tests.
    Do not repeat existing tests, only add new ones.
    Make sure the new tests follow the same structure and style as the existing code.
    """

    # SSE generator for additional tests
    def sse():
        try:
            # Build payload for Ollama streaming
            payload = {
                "model": ollama_model,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.3, "max_tokens": 2000},
            }
            raw_accum = ""
            try:
                with requests.post(f"{OLLAMA_URL}/api/generate", json=payload, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    for line in r.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        try:
                            part = json.loads(line)
                        except Exception:
                            part = {"response": line}
                        token = part.get("response") or ""
                        if token:
                            raw_accum += token
                            try:
                                event_payload = {"delta": token}
                                yield f"event: delta\ndata: {json.dumps(event_payload)}\n\n"
                            except Exception:
                                pass

                    final_text = raw_accum.strip()
            except requests.RequestException as e:
                yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"
                final_text = ""

            # Send the completed additional tests
            yield f"event: additional_tests\ndata: {json.dumps({'content': final_text})}\n\n"

        except Exception as e:
            tb = traceback.format_exc()
            yield f"event: error\ndata: {json.dumps({'message': str(e), 'trace': tb})}\n\n"

        yield "event: done\ndata: {}\n\n"

    headers = {
        "Cache-Control":"no-cache",
        "X-Accel-Buffering":"no",
        "Content-Type":"text/event-stream",
        "Connection":"keep-alive",
    }
    return Response(stream_with_context(sse()), headers=headers)

# Add security headers
@app.after_request
def add_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    return response

# Add health check endpoint
@app.route("/health")
def health_check():
    try:
        # Check MongoDB connection
        mongo.db.command('ping')
        # Check Ollama connection
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        return jsonify({"status": "healthy"}), 200
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

# Add request validation
def validate_generate_request(params):
    errors = []
    if not any([params.get("prompt"), params.get("openapi_spec"), params.get("java_class")]):
        errors.append("No input provided")
    if not params.get("language"):
        errors.append("Language is required")
    if not params.get("framework"):
        errors.append("Framework is required")
    if not params.get("ollama_model"):
        errors.append("Model is required")
    return errors

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5002, debug=True,threaded=True)

















<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI Code Generator</title>
<script src="https://cdn.tailwindcss.com"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/codemirror.min.css">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/theme/material-darker.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/codemirror.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/mode/groovy/groovy.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/mode/java/java.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/mode/yaml/yaml.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/mode/python/python.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.15/mode/javascript/javascript.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js"></script>
<style>
body { background-color: #f0f2f5; }
.CodeMirror { height: 100%; font-size: 14px; border-radius: 0.5rem; }
.file-tree ul { padding-left: 1rem; }
.file-tree li { list-style: none; padding: 0.25rem 0.5rem; cursor: pointer; border-radius: 0.25rem; }
.file-tree li:hover { background-color: #e5e7eb; }
.file-tree .active-file { background-color: #3b82f6; color: white; }
.loader { border: 4px solid #f3f3f3; border-top: 4px solid #3498db; border-radius: 50%; width: 40px; height: 40px; animation: spin 1s linear infinite; }
@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
.input-tab { cursor: pointer; padding: 0.5rem 1rem; border-radius: 0.5rem; margin-right: 0.5rem; }
.input-tab.active { background-color: #3b82f6; color: white; }
.history-item { cursor: pointer; transition: all 0.2s; }
.history-item:hover { background-color: #f0f5ff; }
.tab-content { display: none; }
.tab-content.active { display: block; }
#history-list { max-height: calc(100vh - 100px); overflow-y: auto; }
</style>
</head>
<body class="min-h-screen flex text-gray-800">

<!-- Sidebar (History) -->
<div class="w-72 h-screen bg-white p-4 overflow-y-auto border-r border-gray-200">
  <h2 class="text-xl font-bold mb-4">History</h2>
  <ul id="history-list" class="space-y-2">
    {% for h in history %}
      <li class="history-item p-2 rounded border border-gray-200" data-id="{{ h._id }}">
        <div class="text-sm text-gray-500">{{ h.timestamp.strftime('%Y-%m-%d %H:%M') if h.timestamp else '' }}</div>
        <div class="font-medium truncate">{{ h.framework }} — {{ h.provider|upper }}</div>
        <div class="text-xs text-gray-500 truncate">{{ h.preview }}</div>
      </li>
    {% endfor %}
  </ul>
</div>

<!-- Main -->
<div class="flex-1 p-8 flex items-center justify-center">
  <div class="max-w-4xl w-full bg-white rounded-2xl shadow-xl p-8">
    <h1 class="text-3xl font-bold text-gray-900 mb-2 text-center">AI Code Generator</h1>
    <p class="text-gray-600 mb-6 text-center">Generate Unit Tests, Functional E2E, or custom code from OpenAPI or freeform prompt.</p>

    <div id="main-form" class="space-y-4">
      <!-- Input Type Tabs -->
      <div class="flex border-b border-gray-200">
        <div class="input-tab active" data-tab="openapi">OpenAPI Spec</div>
        <div class="input-tab" data-tab="java">Java Class</div>
        <div class="input-tab" data-tab="freeform">Freeform Prompt</div>
      </div>

 <!-- OpenAPI Input -->
      <div id="openapi-input" class="tab-content active">
        <textarea id="code" placeholder="Paste OpenAPI YAML..." rows="6" class="w-full p-3 border border-gray-300 rounded-lg shadow-inner"></textarea>
        <div class="pt-2 flex gap-2">
          <input type="file" id="openapi-file" accept=".yaml,.yml,.json" class="flex-1 p-2 border rounded-lg" />
          <button id="upload-btn" class="bg-gray-200 px-4 py-2 rounded-lg font-semibold hover:bg-gray-300">Upload</button>
        </div>
      </div>

      <!-- Java Class Input -->
      <div id="java-input" class="tab-content">
        <textarea id="java-class" placeholder="Paste Java class code..." rows="6" class="w-full p-3 border border-gray-300 rounded-lg shadow-inner"></textarea>
      </div>

      <!-- Freeform Input -->
      <div id="freeform-input" class="tab-content">
        <textarea id="freeform-prompt" placeholder="Describe what code you want to generate..." rows="6" class="w-full p-3 border border-gray-300 rounded-lg shadow-inner"></textarea>
      </div>

      <!-- Requirements -->
      <div id="requirements-section">
        <label class="block text-sm font-medium mb-1">Additional Requirements</label>
        <textarea id="requirements" placeholder="Any specific requirements for the test generation..." rows="2" class="w-full p-3 border border-gray-300 rounded-lg shadow-inner"></textarea>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
        <div><label class="block text-sm font-medium mb-1">Language</label>
          <select id="language" class="w-full p-2 border border-gray-300 rounded-lg">
            <option value="Java">Java</option>
            <option value="Groovy">Groovy</option>
            <option value="Python">Python</option>
            <option value="JavaScript">JavaScript</option>
          </select>
        </div>
        <div><label class="block text-sm font-medium mb-1">Framework</label>
          <select id="framework" class="w-full p-2 border border-gray-300 rounded-lg">
            <option value="JUnit">JUnit</option>
            <option value="Spock">Spock</option>
            <option value="pytest">pytest</option>
            <option value="Jest">Jest</option>
          </select>
        </div>
        <div><label class="block text-sm font-medium mb-1">Ollama Model</label><select id="ollama-model" class="w-full p-2 border rounded-lg"></select></div>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
        <button id="junit-btn" class="w-full bg-white text-gray-800 py-3 rounded-lg font-semibold border-2 border-gray-300 hover:border-blue-500 hover:bg-blue-50 transition">Unit Tests</button>
        <button id="functional-btn" class="w-full bg-white text-gray-800 py-3 rounded-lg font-semibold border-2 border-gray-300 hover:border-green-500 hover:bg-green-50 transition">Functional E2E</button>
        <button id="generate-btn" class="w-full bg-blue-600 text-white py-3 rounded-lg font-semibold hover:bg-blue-700 transition-transform transform hover:scale-101">
          <span id="generate-btn-text">Generate Code</span><div id="generate-loader" class="loader h-6 w-6 border-2 mx-auto hidden"></div>
        </button>
      </div>
    </div>
  </div>
</div>
<!-- Modal -->
<div id="suite-explorer-modal" class="fixed inset-0 bg-black bg-opacity-60 flex items-center justify-center hidden z-50 p-4">
  <div class="bg-white w-full h-full max-w-6xl max-h-[90vh] rounded-2xl shadow-2xl flex flex-col p-6">
    <div class="flex justify-between items-center mb-4 pb-4 border-b">
      <h2 class="text-2xl font-bold">Generated Code</h2>
      <div>
        <button id="download-zip-btn" class="bg-blue-600 text-white px-4 py-2 rounded-lg font-semibold hover:bg-blue-700 mr-2">Download as .zip</button>
        <button id="copy-code-btn" class="bg-green-600 text-white px-4 py-2 rounded-lg font-semibold hover:bg-green-700 mr-2">Copy Code</button>
        <button id="close-modal-btn" class="bg-gray-200 px-4 py-2 rounded-lg font-semibold hover:bg-gray-300">Close</button>
      </div>
    </div>
    <div class="flex-1 flex gap-6 overflow-hidden">
      <div class="w-1/4 bg-gray-50 p-4 rounded-lg overflow-y-auto file-tree">
        <div class="mb-4">
          <h3 class="font-bold mb-2">Original Input</h3>
          <ul>
            <li id="original-spec-tab" class="p-2 rounded hover:bg-gray-200 cursor-pointer text-blue-600 font-medium">OpenAPI Spec</li>
            <li id="original-java-tab" class="p-2 rounded hover:bg-gray-200 cursor-pointer hidden">Java Class</li>
            <li id="original-freeform-tab" class="p-2 rounded hover:bg-gray-200 cursor-pointer hidden">Freeform Prompt</li>
          </ul>
        </div>
        <div>
          <h3 class="font-bold mb-2">Generated Files</h3>
          <div id="file-tree-container"><ul></ul></div>
        </div>
      </div>
      <div id="code-editor-container" class="w-3/4 h-full"></div>
    </div>
    <div id="additional-options" class="mt-4 p-4 bg-gray-100 rounded-lg hidden">
      <h3 class="font-bold mb-2">Need additional test cases?</h3>
      <div class="flex gap-2">
        <button id="add-edge-cases" class="bg-blue-500 text-white px-3 py-1 rounded">Add Edge Cases</button>
        <button id="add-error-tests" class="bg-red-500 text-white px-3 py-1 rounded">Add Error Tests</button>
        <button id="add-performance" class="bg-green-500 text-white px-3 py-1 rounded">Add Performance Tests</button>
      </div>
    </div>
  </div>
</div>



<script>
let codeEditor;

window.addEventListener("DOMContentLoaded", () => {
    // Initialize CodeMirror
    const editorElement = document.getElementById("code-editor");
    codeEditor = CodeMirror.fromTextArea(editorElement, {
        mode: "text/x-java",
        theme: "material-darker",
        lineNumbers: true,
        indentUnit: 4,
        autoCloseBrackets: true,
        matchBrackets: true,
        styleActiveLine: true,
        lineWrapping: true,
        foldGutter: true,
        gutters: ["CodeMirror-linenumbers", "CodeMirror-foldgutter"],
        extraKeys: {"Ctrl-Q": function(cm){ cm.foldCode(cm.getCursor()); }},
        foldOptions: {
            widget: (from, to) => {
                let count = to.line - from.line;
                return ` ...${count} lines... `;
            }
        }
    });
    
    // Initial editor size
    codeEditor.setSize("100%", "100%");
});

let testSuiteData = {};
let currentEditingPath = null;
let currentMode = 'openapi'; // 'openapi', 'java', or 'freeform'
let originalContent = {
  spec: "",
  java: "",
  freeform: ""
};
let currentHistoryId = null;
let currentLanguage = "Java";

function initializeCodeEditor(language="Java", modeOverride = null){
  currentLanguage = language;
  let mode = modeOverride;
  if (!mode) {
    if (language.toLowerCase() === "java") mode = "text/x-java";
    else if (language.toLowerCase() === "groovy") mode = "text/x-groovy";
    else if (language.toLowerCase() === "python") mode = "python";
    else if (language.toLowerCase() === "javascript") mode = "javascript";
    else if (language.toLowerCase() === "yaml") mode = "yaml";
    else mode = "text/plain";
  }
   if(!codeEditor){
    codeEditor = CodeMirror(document.getElementById("code-editor-container"), {
      lineNumbers: true,
      mode,
      theme: "material-darker",
      lineWrapping: true,
      readOnly: false
    });
  } else {
    codeEditor.setOption("mode", mode);
  }
}
async function loadOllamaModels(){
  try{
    const res = await fetch("/ollama_models");
    if(!res.ok) return;
    const models = await res.json();
    const sel = document.getElementById("ollama-model");
    sel.innerHTML = "";
    (models || []).forEach(m => {
      const opt = document.createElement("option");
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    });
    // Set default model if available
    if (models && models.length > 0) {
      sel.value = models[0];
    }
  }catch(e){
    console
  }
}

// Tab switching
document.querySelectorAll('.input-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.input-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

    tab.classList.add('active');
    currentMode = tab.dataset.tab;
    document.getElementById(`${tab.dataset.tab}-input`).classList.add('active');
  });
});

window.addEventListener("DOMContentLoaded", () => {
  loadOllamaModels();
  initializeCodeEditor();
});

document.getElementById("upload-btn").addEventListener("click", async ()=>{
  const fileInput = document.getElementById("openapi-file");
  if(!fileInput.files.length) return alert("Please select a file.");
  const file = fileInput.files[0];
  const form = new FormData(); form.append("file", file);
  try{
    const res = await fetch("/upload_yaml", {method:"POST", body: form});
    if(!res.ok) throw new Error("Upload failed");
    const data = await res.json();
    document.getElementById("code").value = data.content || "";
    alert(`File "${data.filename}" loaded successfully`);
  }catch(e){
    alert("Failed to upload file: " + e.message);
  }
});
function openCodePromptModal(mode){
  let openapiSpec = "", javaClass = "", userPrompt = "";

  if (mode === 'junit') {
    javaClass = document.getElementById("java-class").value;
    if (!javaClass) return alert("Please provide a Java class first.");
    originalContent.java = javaClass;
    document.getElementById("original-java-tab").classList.remove("hidden");
    document.getElementById("original-spec-tab").classList.add("hidden");
    document.getElementById("original-freeform-tab").classList.add("hidden");
  } else if (mode === 'openapi') {
    openapiSpec = document.getElementById("code").value;
    if (!openapiSpec) return alert("Please provide an OpenAPI spec first.");
    originalContent.spec = openapiSpec;
    document.getElementById("original-spec-tab").classList.remove("hidden");
    document.getElementById("original-java-tab").classList.add("hidden");
    document.getElementById("original-freeform-tab").classList.add("hidden");
  } else { // freeform
    userPrompt = document.getElementById("freeform-prompt").value;
    if (!userPrompt) return alert("Please provide a prompt first.");
    originalContent.freeform = userPrompt;
    document.getElementById("original-freeform-tab").classList.remove("hidden");
    document.getElementById("original-spec-tab").classList.add("hidden");
    document.getElementById("original-java-tab").classList.add("hidden");
  }

  const requirements = document.getElementById("requirements").value;
  const language = document.getElementById("language").value || "Java";
  const framework = document.getElementById("framework").value || "JUnit";
  const ollama_model = document.getElementById("ollama-model")?.value || "llama3.1";

  document.getElementById("suite-explorer-modal").classList.remove("hidden");
  initializeCodeEditor(language);
  codeEditor.setValue("// Generating code...");
  testSuiteData = {};
  document.getElementById("file-tree-container").innerHTML = "<ul></ul>";
  document.getElementById("generate-loader").classList.remove("hidden");
  document.getElementById("generate-btn-text").style.display = "none";
  document.getElementById("additional-options").classList.add("hidden");
  currentHistoryId = null;

  // Determine the test type based on the mode
  let testType = "";
  if (mode === 'openapi') testType = "functional_e2e";

  // Start the SSE connection for streaming
  const url = `/generate-code?prompt=${encodeURIComponent(userPrompt)}&openapi_spec=${encodeURIComponent(openapiSpec)}&java_class=${encodeURIComponent(javaClass)}&requirements=${encodeURIComponent(requirements)}&language=${encodeURIComponent(language)}&framework=${encodeURIComponent(framework)}&ollama_model=${encodeURIComponent(ollama_model)}&test_type=${testType}`;

  const eventSource = setupEventSourceWithRetry(url);

  eventSource.addEventListener('ping', function(event) {
    // Connection established
  });

  eventSource.addEventListener('delta', function(event) {
    const data = JSON.parse(event.data);
    handleSseEvent('delta', data);
  });

  eventSource.addEventListener('file', function(event) {
    const data = JSON.parse(event.data);
    handleSseEvent('file', data);
  });

  eventSource.addEventListener('suite', function(event) {
    const data = JSON.parse(event.data);
    handleSseEvent('suite', data);
  });

  eventSource.addEventListener('history_id', function(event) {
    const data = JSON.parse(event.data);
    currentHistoryId = data.history_id;
  });

  eventSource.addEventListener('error', function(event) {
    const data = JSON.parse(event.data);
    handleSseEvent('error', data);
  });

  eventSource.addEventListener('done', function(event) {
    handleSseEvent('done', {});
    eventSource.close();
  });

  eventSource.onerror = function(error) {
    console.error("EventSource error:", error);
    eventSource.close();
    document.getElementById("generate-loader").classList.add("hidden");
    document.getElementById("generate-btn-text").style.display = "";
    alert("Streaming error occurred. Please try again.");
  };

  // Store the event source so we can close it later
  window.currentEventSource = eventSource;
}

function setupEventSourceWithRetry(url, maxRetries = 3, retryDelay = 1000) {
    let retryCount = 0;
    let eventSource = null;
    
    function connect() {
        if (eventSource) {
            eventSource.close();
        }
        
        eventSource = new EventSource(url);
        
        eventSource.onopen = () => {
            retryCount = 0;
            console.log("Connection established");
        };
        
        eventSource.onerror = (error) => {
            console.error("EventSource error:", error);
            eventSource.close();
            
            if (retryCount < maxRetries) {
                retryCount++;
                console.log(`Retrying connection (${retryCount}/${maxRetries})...`);
                setTimeout(connect, retryDelay * retryCount);
            } else {
                handleConnectionFailure();
            }
        };
        
        // Set up event listeners
        ['start', 'delta', 'file', 'suite', 'error', 'done'].forEach(evt => {
            eventSource.addEventListener(evt, function(e) {
                try {
                    const data = e.data ? JSON.parse(e.data) : {};
                    handleSseEvent(evt, data);
                } catch (error) {
                    console.error(`Error handling ${evt} event:`, error);
                }
            });
        });
        
        return eventSource;
    }
    
    function handleConnectionFailure() {
        document.getElementById("generate-loader").classList.add("hidden");
        document.getElementById("generate-btn-text").style.display = "";
        alert("Failed to connect after multiple retries. Please try again.");
    }
    
    return connect();
}

function handleSseEvent(evt, payload) {
    console.log('SSE Event:', evt, payload);
    
    switch(evt) {
        case 'start':
            // Clear previous state
            testSuiteData = {};
            document.getElementById("file-tree-container").querySelector("ul").innerHTML = "";
            codeEditor.setValue("");
            // Create default file
            const defaultPath = `GeneratedCode${getFileExtension(currentLanguage)}`;
            testSuiteData[defaultPath] = "";
            renderFileInTree(defaultPath);
            currentEditingPath = defaultPath;
            break;

        case 'delta':
            if (payload && (payload.content || payload.delta)) {
                const content = payload.content || payload.delta;
                // Use default path if none specified
                const path = payload.path || `GeneratedCode${getFileExtension(currentLanguage)}`;
                
                // Initialize file if needed
                if (!testSuiteData[path]) {
                    testSuiteData[path] = "";
                    renderFileInTree(path);
                }
                
                // Append content
                testSuiteData[path] += content;
                
                // Update editor if this is the active file
                if (!currentEditingPath) {
                    currentEditingPath = path;
                }
                
                if (currentEditingPath === path) {
                    codeEditor.setValue(testSuiteData[path]);
                    codeEditor.setCursor(codeEditor.lineCount(), 0);
                    setTimeout(() => codeEditor.refresh(), 0);
                }
            }
            break;

        case 'file':
            if (payload && payload.content) {
                const path = payload.path || `GeneratedCode${getFileExtension(currentLanguage)}`;
                testSuiteData[path] = payload.content;
                renderFileInTree(path);
                
                // Select first file if none selected
                if (!currentEditingPath) {
                    selectFile(path);
                }
            }
            break;

        case 'suite':
            if (payload && payload.files) {
                payload.files.forEach(path => {
                    if (testSuiteData[path]) {
                        renderFileInTree(path);
                    }
                });
            }
            break;

        case 'error':
            console.error("Generation error:", payload.message);
            alert("Error during generation: " + payload.message);
            document.getElementById("generate-loader").classList.add("hidden");
            document.getElementById("generate-btn-text").style.display = "";
            break;

        case 'done':
            document.getElementById("generate-loader").classList.add("hidden");
            document.getElementById("generate-btn-text").style.display = "";
            document.getElementById("additional-options").classList.remove("hidden");
            // Ensure content is displayed
            if (currentEditingPath && testSuiteData[currentEditingPath]) {
                codeEditor.setValue(testSuiteData[currentEditingPath]);
                codeEditor.refresh();
            }
            break;
    }
}

function renderFileInTree(path) {
    const ul = document.getElementById("file-tree-container").querySelector("ul");
    if (!ul.querySelector(`[data-path="${path}"]`)) {
        const li = document.createElement("li");
        li.dataset.path = path;
        li.textContent = path.split("/").pop();
        li.addEventListener("click", () => selectFile(path));
        ul.appendChild(li);
    }
}

function selectFile(path) {
    // Update active file highlighting
    const ul = document.getElementById("file-tree-container").querySelector("ul");
    ul.querySelectorAll("li").forEach(li => li.classList.remove("active-file"));
    const li = ul.querySelector(`[data-path="${path}"]`);
    if (li) li.classList.add("active-file");

    // Update editor content
    currentEditingPath = path;
    let content = testSuiteData[path] || "";
    
    // Format the content before setting it
    const mode = getEditorMode(path);
    content = formatCode(content, mode);
    
    codeEditor.setValue(content);
    codeEditor.setOption("mode", mode);
    
    // Format and refresh
    setTimeout(() => {
        try {
            const totalLines = codeEditor.lineCount();
            codeEditor.autoFormatRange(
                {line: 0, ch: 0},
                {line: totalLines, ch: codeEditor.getLine(totalLines - 1).length}
            );
        } catch (e) {
            console.warn('Auto-formatting failed:', e);
        }
        codeEditor.refresh();
    }, 0);
}

function getEditorMode(path) {
    const ext = path.split('.').pop().toLowerCase();
    switch(ext) {
        case 'java': return 'text/x-java';
        case 'groovy': return 'groovy';
        case 'py': return 'python';
        case 'js': return 'javascript';
        case 'yaml':
        case 'yml': return 'yaml';
        default: return 'text/plain';
    }
}

// Add this after your existing window.addEventListener("DOMContentLoaded"...)
document.addEventListener("DOMContentLoaded", function() {
    // Generate Code button
    document.getElementById("generate-btn").addEventListener("click", function() {
        openCodePromptModal(currentMode);
    });

    // Functional E2E button
    document.getElementById("functional-btn").addEventListener("click", function() {
        // Force OpenAPI mode for functional tests
        currentMode = 'openapi';
        openCodePromptModal('openapi');
    });

    // Unit Tests button (for completeness)
    document.getElementById("junit-btn").addEventListener("click", function() {
        currentMode = 'java';
        openCodePromptModal('junit');
    });

    // Close modal button
    document.getElementById("close-modal-btn").addEventListener("click", function() {
        document.getElementById("suite-explorer-modal").classList.add("hidden");
        if (window.currentEventSource) {
            window.currentEventSource.close();
        }
    });

    // Initialize original content tabs
    document.getElementById("original-spec-tab").addEventListener("click", function() {
        codeEditor.setValue(originalContent.spec || "");
        codeEditor.setOption("mode", "yaml");
    });

    document.getElementById("original-java-tab").addEventListener("click", function() {
        codeEditor.setValue(originalContent.java || "");
        codeEditor.setOption("mode", "text/x-java");
    });

    document.getElementById("original-freeform-tab").addEventListener("click", function() {
        codeEditor.setValue(originalContent.freeform || "");
        codeEditor.setOption("mode", "text/plain");
    });
});

// Add this helper function for file extensions if not already present
function getFileExtension(language) {
    switch(language.toLowerCase()) {
        case 'java': return '.java';
        case 'groovy': return '.groovy';
        case 'python': return '.py';
        case 'javascript': return '.js';
        case 'yaml': return '.yaml';
        default: return '.txt';
    }
}

// Add auto-formatting helper function
function formatCode(code, mode) {
    // Basic indentation rules
    const lines = code.split('\n');
    let formatted = '';
    let indentLevel = 0;
    
    for (let line of lines) {
        line = line.trim();
        
        // Decrease indent for closing braces/brackets
        if (line.match(/^[}\])]/) && indentLevel > 0) {
            indentLevel--;
        }
        
        // Add proper indentation
        formatted += '    '.repeat(indentLevel) + line + '\n';
        
        // Increase indent for opening braces/brackets
        if (line.match(/[{\[(]$/)) {
            indentLevel++;
        }
    }
    
    return formatted.trim();
}

// Add this new formatting function
function formatJavaLikeCode(code) {
    let formatted = '';
    let indentLevel = 0;
    let inComment = false;
    let inString = false;
    let lastChar = '';
    
    // Split by newlines but preserve empty lines
    const lines = code.split(/\n/);
    
    for (let line of lines) {
        line = line.trim();
        if (!line) {
            formatted += '\n';
            continue;
        }
        
        // Handle indentation for closing braces
        if (line.startsWith('}') || line.startsWith(')')) {
            indentLevel = Math.max(0, indentLevel - 1);
        }
        
        // Add proper indentation
        formatted += '    '.repeat(indentLevel) + line + '\n';
        
        // Count braces for next line's indentation
        for (let i = 0; i < line.length; i++) {
            const char = line[i];
            
            if (char === '"' && lastChar !== '\\') {
                inString = !inString;
            }
            
            if (!inString) {
                if (char === '/' && line[i + 1] === '*') {
                    inComment = true;
                }
                if (char === '*' && line[i + 1] === '/') {
                    inComment = false;
                }
                if (!inComment && (char === '{' || char === '(')) {
                    indentLevel++;
                }
                if (!inComment && (char === '}' || char === ')')) {
                    indentLevel = Math.max(0, indentLevel - 1);
                }
            }
            
            lastChar = char;
        }
    }
    
    return formatted.trim();
}

// Add these functions after your existing JavaScript code
function addEdgeCases() {
    const currentContent = codeEditor.getValue();
    const language = currentLanguage || 'Java';
    const framework = currentFramework || 'JUnit';
    
    generateAdditionalTests('edge', currentContent, language, framework);
}

function addErrorTests() {
    const currentContent = codeEditor.getValue();
    const language = currentLanguage || 'Java';
    const framework = currentFramework || 'JUnit';
    
    generateAdditionalTests('error', currentContent, language, framework);
}

function addPerformanceTests() {
    const currentContent = codeEditor.getValue();
    const language = currentLanguage || 'Java';
    const framework = currentFramework || 'JUnit';
    
    generateAdditionalTests('performance', currentContent, language, framework);
}

function generateAdditionalTests(testType, currentContent, language, framework) {
    const url = `/add-tests?test_type=${testType}&language=${language}&framework=${framework}&current_content=${encodeURIComponent(currentContent)}`;
    
    // Show loading state
    document.getElementById("generate-loader").classList.remove("hidden");
    
    const eventSource = new EventSource(url);
    
    eventSource.addEventListener('delta', function(e) {
        const data = JSON.parse(e.data);
        if (data.delta) {
            const cleanedDelta = cleanReceivedContent(data.delta);
            appendToEditor(cleanedDelta);
        }
    });
    
    eventSource.addEventListener('error', function(e) {
        const data = JSON.parse(e.data);
        console.error('Error:', data.message);
        alert('Error generating additional tests: ' + data.message);
        eventSource.close();
        document.getElementById("generate-loader").classList.add("hidden");
    });
    
    eventSource.addEventListener('done', function() {
        eventSource.close();
        document.getElementById("generate-loader").classList.add("hidden");
    });
}

// Update copy button functionality
document.getElementById("copy-code-btn").addEventListener("click", function() {
    const content = codeEditor.getValue();
    navigator.clipboard.writeText(content).then(function() {
        // Show success feedback
        const btn = document.getElementById("copy-code-btn");
        const originalText = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => btn.textContent = originalText, 2000);
    }).catch(function(err) {
        console.error('Failed to copy:', err);
        alert('Failed to copy code to clipboard');
    });
});

// Add event listeners for test buttons
document.addEventListener('DOMContentLoaded', function() {
    document.getElementById("edge-cases-btn").addEventListener("click", addEdgeCases);
    document.getElementById("error-tests-btn").addEventListener("click", addErrorTests);
    document.getElementById("performance-tests-btn").addEventListener("click", addPerformanceTests);
});
</script></script>
</body></body>
</html></html>

