# Starts the Neuron Explorer (Gemma 4 or Inkling-2-Mini) at http://127.0.0.1:8000
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
Start-Process "http://127.0.0.1:8000"
& .\.venv\Scripts\python.exe app\server.py
