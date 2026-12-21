from hashlib import sha256
from pathlib import Path
import posixpath
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco as mj

CACHE = Path(".cache")
SOURCE = Path("../libero/cache")
XML = (SOURCE / "left/0.xml").read_bytes()
ASSETS = "https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/assets/"
WHEEL = "https://files.pythonhosted.org/packages/2e/08/fe231064caaf2766d47818ca12fd8acf10dc4e762a33dabc6293e83bfead/robosuite-1.4.0-py3-none-any.whl"


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
            if r.headers.get("Content-Length"):
                assert len(data) == int(r.headers["Content-Length"])
        path.write_bytes(data)
        print(path, len(data), flush=True)
    return path


def model():
    wheel = fetch(WHEEL, CACHE / "robosuite.whl")
    assert sha256(wheel.read_bytes()).hexdigest() == "aba065e7b36745738cede259457b2cb349427f3608728d867ef3a2034cb62994"
    root = ET.fromstring(XML)
    root.find("compiler").attrib.pop("meshdir")
    with ZipFile(wheel) as z:
        for asset in root.find("asset"):
            if "file" not in asset.attrib:
                continue
            path = posixpath.normpath(asset.get("file").split("/assets/")[1])
            out = CACHE / path
            if path.startswith(("robots/", "grippers/")):
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read("robosuite/models/assets/" + path))
            else:
                fetch(ASSETS + path, out)
            asset.set("file", out.resolve().as_posix())
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


if __name__ == "__main__":
    m = model()
    print(m.nq, m.nv, m.ngeom, m.opt.timestep, m.body_mass)
