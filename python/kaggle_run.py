"""Run a command from this repo on a Kaggle GPU and bring back results/."""
import base64, io, json, pathlib, re, shutil, subprocess, sys, tarfile, tempfile, time

USER = "fmdcmota"
KERNEL = f"{USER}/cuda-allocator-run"
POLL = 20                # seconds between status checks
ROOT = pathlib.Path(__file__).resolve().parents[1]

REMOTE = '''
import base64, io, os, pathlib, shutil, subprocess, tarfile
repo = pathlib.Path("/tmp/tessera")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{code}"))).extractall(repo)
(repo / "results").mkdir(exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
done = subprocess.run(["bash", "-c", {command!r}], cwd=repo, env=env)
(repo / "results" / "exit_code.txt").write_text(str(done.returncode))
shutil.copytree(repo / "results", "/kaggle/working/results", dirs_exist_ok=True)
'''

def kaggle(*args):
    r = subprocess.run(["kaggle", "kernels", *args], capture_output=True, text=True)
    return r.stdout + r.stderr

def pack():
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"],
                           cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in names:
            if name and (ROOT / name).is_file() and not name.startswith(("traces/", "results/")):
                tar.add(ROOT / name, name)
    return base64.b64encode(buffer.getvalue()).decode()

def main(command):
    shutil.rmtree(ROOT / "results" / "kaggle", ignore_errors=True)   # clear the last run
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        (folder / "run.py").write_text(REMOTE.format(code=pack(), command=command), encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": KERNEL, "title": "CUDA allocator run", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaTeslaT4"}))
        pushed = kaggle("push", "-p", str(folder))
    print(pushed)
    version = re.search(r"version (\d+) successfully pushed", pushed)
    if not version:
        sys.exit("Kaggle did not accept the run")
    run = f"{KERNEL}/{version[1]}"
    while re.search(r"QUEUED|RUNNING|NEW", status := kaggle("status", run)):
        time.sleep(POLL)
    print(status)
    out = ROOT / "results" / "kaggle"
    print(kaggle("output", run, "-p", str(out), "-o"))
    code = out / "results" / "exit_code.txt"
    sys.exit(int(code.read_text()) if code.exists() else "No results came back. Read the log on kaggle.com")

if __name__ == "__main__":
    main(sys.argv[1])
