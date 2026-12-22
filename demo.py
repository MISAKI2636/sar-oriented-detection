from tempfile import TemporaryDirectory
from pathlib import Path
from PIL import Image
from convert import convert_dota_to_yolo_obb

with TemporaryDirectory() as tmp:
    d=Path(tmp)
    (d/"images").mkdir()
    (d/"labels").mkdir()
    Image.new("RGB",(800,400)).save(d/"images/example.png")
    (d/"labels/example.txt").write_text("200 80 360 160 340 200 180 120 ship 0\n",encoding="utf8")
    convert_dota_to_yolo_obb(d,d/"result")
    line=(d/"result/labels/train/example.txt").read_text(encoding="utf8").split()
    assert line[0]=="0" and list(map(float,line[1:]))==[.25,.2,.45,.4,.425,.5,.225,.3]
    print("PASS | 800x400 | 4 vertices")
