#!/bin/bash

echo "========================================"
echo " RAG 챗봇 환경 설치 스크립트 (macOS)"
echo "========================================"
echo ""

# pip 업그레이드
echo "[1/4] pip 업그레이드 중..."
python3 -m pip install --upgrade pip
if [ $? -ne 0 ]; then
    echo "오류: pip 업그레이드 실패. Python3이 설치되어 있는지 확인하세요."
    exit 1
fi

# 패키지 설치
echo ""
echo "[2/4] 패키지 설치 중... (시간이 걸릴 수 있습니다)"
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "오류: 패키지 설치 실패."
    exit 1
fi

# Ollama 설치 확인 및 자동 설치
echo ""
echo "[3/4] Ollama 확인 중..."
if ! command -v ollama &> /dev/null; then
    echo "Ollama가 설치되어 있지 않습니다. 자동 설치를 시작합니다..."
    curl -fsSL https://ollama.com/install.sh | sh
    if [ $? -ne 0 ]; then
        echo "오류: Ollama 자동 설치 실패."
        echo "수동 설치: https://ollama.com/download 에서 macOS용 설치파일을 받으세요."
        exit 1
    fi
    echo "Ollama 설치 완료."
fi

# Ollama 서버 실행 확인 및 시작
if ! pgrep -x "ollama" > /dev/null; then
    echo "Ollama 서버를 백그라운드에서 시작합니다..."
    ollama serve &> /dev/null &
    sleep 3
fi

# 모델 다운로드
echo "모델 다운로드 중... (qwen2.5:7b, 약 4~5GB, 시간이 걸립니다)"
ollama pull qwen2.5:7b
if [ $? -ne 0 ]; then
    echo "경고: 모델 다운로드 실패. 아래 명령어로 수동 실행하세요:"
    echo "  ollama pull qwen2.5:7b"
fi

echo ""
echo "[4/4] 설치 완료!"
echo ""
echo "========================================"
echo " 실행 방법: python3 app.py"
echo " 접속 주소: http://localhost:5000"
echo "========================================"
echo ""
