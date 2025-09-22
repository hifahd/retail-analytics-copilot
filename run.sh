#!/bin/bash

echo "============================================"
echo "     Retail Analytics Copilot Runner"
echo "============================================"
echo

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama is not installed."
    echo "Please install from: https://ollama.ai"
    exit 1
fi

# Start Ollama if not running
if ! pgrep -x "ollama" > /dev/null; then
    echo "Starting Ollama service..."
    ollama serve &
    OLLAMA_PID=$!
    sleep 3
    echo "✅ Ollama started"
else
    echo "✅ Ollama already running"
fi

# Check/pull model
MODEL="phi3.5:3.8b-mini-instruct-q4_K_M"
echo "Checking model..."
if ! ollama list | grep -q "$MODEL"; then
    echo "Downloading model (this may take a few minutes)..."
    ollama pull $MODEL
fi
echo "✅ Model ready"

# Setup Python environment
echo "Setting up Python environment..."
rm -rf venv
python3 -m venv venv
./venv/bin/pip install --upgrade pip -q
./venv/bin/pip install -r requirements.txt -q
echo "✅ Dependencies installed"

# Run the program
echo
echo "Running Retail Analytics Agent..."
echo "============================================"
./venv/bin/python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl

echo
echo "✅ Complete! Results in outputs_hybrid.jsonl"