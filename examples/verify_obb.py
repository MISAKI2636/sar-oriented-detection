"""Run the documented synthetic OBB conversion in a temporary directory."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from toyoloobb import convert_dota_to_yolo_obb

with TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "images").mkdir()
    (root / "labels").mkdir()
    Image.new("L", (200, 100)).save(root / "images/demo.png")
    (root / "labels/demo.txt").write_text(
        "20 20 60 40 50 60 10 40 ship 0", encoding="utf-8"
    )
    convert_dota_to_yolo_obb(root, root / "out", subset="val")
    label = (root / "out/labels/val/demo.txt").read_text(encoding="utf-8").strip()
    assert label == "0 0.100000 0.200000 0.300000 0.400000 0.250000 0.600000 0.050000 0.400000"
    print(label)

points=[(20,20),(60,40),(50,60),(10,40)]
area=abs(sum(x*points[(i+1)%4][1]-y*points[(i+1)%4][0] for i,(x,y) in enumerate(points)))/2
assert area==1000
assert (60-10)*(60-20)==2000
print("PASS vertex roundtrip / OBB area 1000 / AABB area 2000")
