@echo off
echo Installing dependencies...
pip install -r requirements.txt pyinstaller
echo Building executable...
pyinstaller --onefile --windowed --name MotionSecurityCamera --collect-data cv2 app.py
echo.
echo Done. Your app is at: dist\MotionSecurityCamera.exe
pause
