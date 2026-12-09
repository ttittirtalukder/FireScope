import glob, os, random
import cv2

random.seed(1)
imgs = glob.glob("data/homefire/**/images/**/*.*", recursive=True)
imgs = [i for i in imgs if i.lower().endswith((".jpg", ".jpeg", ".png"))]
os.makedirs("outputs/check_homefire", exist_ok=True)
saved = 0
for im in random.sample(imgs, min(60, len(imgs))):
    lp = os.path.splitext(im.replace("/images/", "/labels/"))[0] + ".txt"
    if not os.path.exists(lp) or os.path.getsize(lp) == 0:
        continue
    img = cv2.imread(im); h, w = img.shape[:2]
    for line in open(lp):
        c, x, y, bw, bh = line.split()[:5]
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        color = (255, 0, 0) if c == "0" else (0, 0, 255)
        cv2.rectangle(img, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)), color, 3)
        cv2.putText(img, f"class {c}", (int(x - bw / 2), int(y - bh / 2) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imwrite(f"outputs/check_homefire/{saved}.jpg", img)
    saved += 1
    if saved == 8:
        break
print("Saved", saved, "images to outputs/check_homefire")