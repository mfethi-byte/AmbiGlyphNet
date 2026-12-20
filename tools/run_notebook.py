import sys, os, time, nbformat
from nbclient import NotebookClient
nb_path, out_path = sys.argv[1], sys.argv[2]
nb = nbformat.read(nb_path, as_version=4)
t = time.time()
client = NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": os.getcwd()}})
try:
    client.execute()
    status = "OK"
except Exception as e:
    status = "FAILED: " + str(e)[-3000:]
nbformat.write(nb, out_path)
print(os.path.basename(nb_path), status, f"{time.time()-t:.0f}s")
