@echo off
REM Bundles exactly what the cloud run needs into medmodel_cloud.zip (~35 MB): scripts + training data. No secrets, no corpus.
cd /d "%~dp0.."
if exist medmodel_cloud.zip del medmodel_cloud.zip
.venv\Scripts\python.exe -c "import zipfile; z=zipfile.ZipFile('medmodel_cloud.zip','w',zipfile.ZIP_DEFLATED); [z.write(f, f) for f in ['train_medical_model.py','config.py','cloud/run_h100.sh','data/sft_v4.jsonl']+[f for f in ['data/consult.jsonl'] if __import__('os').path.exists(f)]]; z.close(); import os; print('medmodel_cloud.zip', round(os.path.getsize('medmodel_cloud.zip')/1e6,1), 'MB')"
echo.
echo Upload medmodel_cloud.zip to the pod (Jupyter upload button), then in the pod terminal:
echo    cd /workspace ^&^& unzip -o medmodel_cloud.zip -d MedModel ^&^& cd MedModel ^&^& bash cloud/run_h100.sh
echo v5: DATASET="pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2" ARTIFICIAL=1500 EXTRA="--responses_only" bash cloud/run_h100.sh
pause
