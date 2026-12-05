"""Interface Colab. As bibliotecas científicas são carregadas em um processo isolado."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def launch(repo,task,persistent=False):
    from google.colab import drive,files
    root = Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive/QuantumCredit")

    venv = repo.parent/(repo.name+"_env")
    py = venv/"bin/python"
    if not py.is_file():
        subprocess.run([sys.executable,"-m","venv","--without-pip","--system-site-packages",str(venv)],check=True)
    subprocess.run([sys.executable,"-m","pip","--python",str(py),"install","--disable-pip-version-check",
                    "-r",str(repo/"configs/stage075_requirements.txt")],check=True)
    with TemporaryDirectory() as tmp:
        exchange = Path(tmp)
        command = [str(py),"-u",str(repo/"src/stage075_colab.py"),str(task),str(root),tmp]
        if persistent:
            command.append("--persistent")
        result = subprocess.run(command,cwd=repo)
        missing = exchange/"missing.json"
        if result.returncode==75 and missing.exists():
            print("Selecione os ZIPs completos das tarefas",json.loads(missing.read_text()))
            for i,content in enumerate(files.upload().values()):
                (exchange/f"input_{i}.zip").write_bytes(content)
            subprocess.run(command,cwd=repo,check=True)
        else:
            result.check_returncode()
        archive = Path(json.loads((exchange/"archive.json").read_text()))
        print("ZIP salvo em",archive)
        files.download(str(archive))
        return archive
