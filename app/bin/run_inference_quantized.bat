@echo off
setlocal

set "PROJECT_HOME=%~dp0..\.."
for %%I in ("%PROJECT_HOME%") do set "PROJECT_HOME=%%~fI"

cd /d "%PROJECT_HOME%"
set USE_TF=0
set USE_FLAX=0
set TRANSFORMERS_NO_TF=1
set HF_ENDPOINT=https://huggingface.co
set HF_HUB_DISABLE_XET=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

set "LAYERDIFF_MODEL=%PROJECT_HOME%\models\quantized\layerdiff3d_nf4"
set "DEPTH_MODEL=%PROJECT_HOME%\models\quantized\marigold_nf4"
set "OUTPUT_DIR=%PROJECT_HOME%\workspace\outputs"

"%PROJECT_HOME%\.venv\Scripts\python.exe" "%PROJECT_HOME%\app\tools\run_inference_clean_psd.py" ^
  --script "%PROJECT_HOME%\app\tools\inference_psd_quantized_stable.py" ^
  --repo_id_layerdiff "%LAYERDIFF_MODEL%" ^
  --repo_id_depth "%DEPTH_MODEL%" ^
  --save_dir "%OUTPUT_DIR%" ^
  %*
