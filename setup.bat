@echo off
chcp 65001 >nul
echo ========================================
echo  RAG 챗봇 환경 설치 스크립트
echo ========================================
echo.

REM pip 업그레이드
echo [1/4] pip 업그레이드 중...
python -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo 오류: pip 업그레이드 실패. Python이 설치되어 있는지 확인하세요.
    pause
    exit /b 1
)

REM 패키지 설치
echo.
echo [2/4] 패키지 설치 중... (시간이 걸릴 수 있습니다)
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo 오류: 패키지 설치 실패.
    pause
    exit /b 1
)

REM Ollama 실행 확인
echo.
echo [3/4] Ollama 모델 다운로드 중... (qwen2.5:7b, 약 4GB)
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 경고: Ollama가 설치되어 있지 않습니다.
    echo Ollama 설치 주소: https://ollama.com/download
    echo Ollama 설치 후 다시 실행하거나, 아래 명령어를 수동으로 실행하세요:
    echo   ollama pull qwen2.5:7b
    goto skip_ollama
)

ollama pull qwen2.5:7b
if %errorlevel% neq 0 (
    echo 경고: 모델 다운로드 실패. Ollama 서비스가 실행 중인지 확인하세요.
    echo 수동 실행: ollama pull qwen2.5:7b
)

:skip_ollama

echo.
echo [4/4] 설치 완료!
echo.
echo ========================================
echo  실행 방법: python app.py
echo  접속 주소: http://localhost:5000
echo ========================================
echo.
pause
