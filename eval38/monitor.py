import json,time,sys
from pathlib import Path
def status():
    data=json.loads(Path("summary.json").read_text())
    return sum("score" in x for tasks in data.values() for x in tasks.values())
start=status()
for _ in range(int(sys.argv[1])):
    if status()!=start or any("Traceback" in Path(log).read_text() for log in ["score.log","lcb.log"]):
        break
    for i in range(4):
        f=Path(f"server{i}.log")
        if time.time()-f.stat().st_mtime>240 and len(Path(f"run{i}.log").read_text().splitlines())<[2038,4073,4073,2035][i]:
            print("No recent completion",i)
            sys.exit(1)
    time.sleep(10)
