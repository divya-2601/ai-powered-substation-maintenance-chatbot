.\venv\Scripts\python.exe -u -m training.generate_qa
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\venv\Scripts\python.exe -u -m training.finetune_embedder
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\venv\Scripts\python.exe -u -m training.evaluate
