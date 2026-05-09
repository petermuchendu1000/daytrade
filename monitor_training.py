import subprocess
import time

print("Monitoring training progress...")
while True:
    result = subprocess.run(['tasklist', '|', 'findstr', 'python'], shell=True, capture_output=True, text=True)
    lines = [l for l in result.stdout.split('\n') if '7992' in l]
    
    if lines:
        parts = lines[0].split()
        memory_kb = int(parts[-2].replace(',', ''))
        memory_mb = memory_kb / 1024
        print(f"Process 7992: {memory_mb:.0f} MB", end='\r')
    else:
        print("Process 7992: COMPLETED")
        break
    
    time.sleep(5)
