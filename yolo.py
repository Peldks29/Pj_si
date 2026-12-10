import argparse, os, zipfile
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="yolo26n.pt")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr0", type=float, default=0.01)
parser.add_argument("--name", default="exp_base")
args = parser.parse_args()

RUTA_DRIVE = "/content/drive/MyDrive/Procesamiento_si/Proyecto/Dataset_final"
ZIP_NAME = "dataset_final_con_test_propio.zip"
WORK_DIR = "/content/ds_trabajo"
RUNS_DIR = "/content/drive/MyDrive/Procesamiento_si/Proyecto/Runs_Final"

if not os.path.exists(f"{WORK_DIR}/data.yaml"):
    os.makedirs(WORK_DIR, exist_ok=True)
    with zipfile.ZipFile(f"{RUTA_DRIVE}/{ZIP_NAME}", "r") as z:
        z.extractall(WORK_DIR)

yolo = YOLO(args.model)
yolo.train(
    data=f"{WORK_DIR}/data.yaml",
    epochs=args.epochs,
    batch=args.batch,
    lr0=args.lr0,
    imgsz=640,
    project=RUNS_DIR,
    name=args.name
)