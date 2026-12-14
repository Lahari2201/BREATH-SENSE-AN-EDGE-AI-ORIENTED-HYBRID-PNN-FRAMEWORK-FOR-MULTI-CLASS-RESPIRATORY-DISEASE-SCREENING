"""Share demo with ngrok tunnel"""
from pyngrok import ngrok
import subprocess
import time
import sys

print("Starting Breath Sense server with public tunnel...")

# Start ngrok tunnel
print("Creating secure tunnel...")
public_url = ngrok.connect(5000)
print(f"\nYour demo is now live at:")
print(f"{public_url.public_url}")
print(f"\nShare this link with your friend for testing!")
print(f"\nKeep this terminal open to keep the demo accessible")
print(f"Press Ctrl+C to stop the server\n")

# Start Flask app
try:
    subprocess.run([sys.executable, "app.py"])
except KeyboardInterrupt:
    print("\nStopping server...")
    ngrok.disconnect(public_url)
    print("Tunnel closed")
