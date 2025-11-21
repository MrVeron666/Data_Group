import subprocess
import webbrowser
import threading
import time

def run_streamlit():
    subprocess.Popen(["streamlit","run","digital_app.py","--server.port","8501","--server.headless","true"], shell=True)

thread = threading.Thread(target=run_streamlit)
thread.start()
time.sleep(2)
webbrowser.open("http://localhost:8501")
