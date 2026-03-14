# PointNet2_Graterkennung (Laserlinien-only)

Dieses Repository wurde konsequent auf **Laserlinien für Graterkennung** reduziert.

## Zielbild
- **Input:** geordnete Laserlinie (`x,z` oder `x,y,z`)
- **Tasks:**
  1. **Linien-Klassifikation** (`IO` / `NIO`)
  2. **Punktweise Segmentierung** (`Grad` / `kein Grad` entlang der Linie)

---

## Warum Segmentierung statt Part-Segmentierung?

Für deinen Fall ist **Semantische Segmentierung** die richtige Wahl:

- Du hast im Kern **eine Objektart** (eine Laserlinie), und innerhalb davon zwei semantische Zustände pro Punkt (`Grad` vs. `kein Grad`).
- **Part-Segmentation** ist eher sinnvoll, wenn ein Objekt aus mehreren wiederkehrenden Teilen besteht **und** zusätzlich Objektklassenkonditionierung nötig ist (wie ShapeNet).
- Für die Graterkennung auf einer einzelnen Linie bringt Part-Segmentation typischerweise keinen Zusatznutzen, aber mehr Komplexität.

➡ Empfehlung: **Erst Segmentierung trainieren**, daraus robuste Merkmale/Ableitungen gewinnen, und optional daraus eine Linien-Klassifikation ableiten (z. B. "hat Linie mindestens X Grad-Punkte?").

---

## Pretraining vs. From-Scratch

### Empfehlung für deinen Use Case
**Primär from-scratch auf deinen echten Laserlinien trainieren.**

Begründung:
- Domain-Gap zu ModelNet/ShapeNet/S3DIS ist sehr groß (3D-Objekte vs. hochpräzise 1D-Profilgeometrie).
- Dein relevantes Merkmal (Grad) ist **sehr lokal und sehr klein** (< 1 mm); generische 3D-Pretraining-Features übertragen oft schlecht.
- Reale Sensorartefakte, Oberflächencharakteristik, Prozessparameter sind entscheidend und in Standarddatensätzen nicht enthalten.

### Wann Pretraining trotzdem testen?
- Nur wenn du sehr wenige gelabelte Linien hast.
- Dann eher mit **selbst-supervised / in-domain pretraining** auf vielen ungelabelten Laserlinien aus deinem Prozess (nicht auf ModelNet).

---

## Repo-Struktur (bereinigt)

```text
laserline/
  io.py
  geometry.py
  dataset.py
  segmentation_dataset.py

data_utils/
  LaserLineDataLoader.py           # backward-compatible alias
  prepare_laserline_dataset.py     # classification split helper

models/
  pointnet2_utils.py
  pointnet2_cls_ssg.py
  laserline_sem_seg.py

train_laserline_classification.py
test_laserline_classification.py
predict_laserline.py

train_laserline_segmentation.py
test_laserline_segmentation.py
```

---

## 1) Klassifikation (IO/NIO)

### Datenlayout
```text
data/laserline_burr/
  train/IO/*.csv
  train/NIO/*.csv
  test/IO/*.csv
  test/NIO/*.csv
```

### Split erzeugen
```bash
python data_utils/prepare_laserline_dataset.py \
  --input_root /pfad/zu/raw_lines \
  --output_root data/laserline_burr \
  --test_ratio 0.2 \
  --copy
```

### Training
```bash
python train_laserline_classification.py \
  --data_root data/laserline_burr \
  --model pointnet2_cls_ssg \
  --log_dir laserline_cls \
  --num_point 1024 \
  --batch_size 32 \
  --epoch 200
```

### Test
```bash
python test_laserline_classification.py \
  --data_root data/laserline_burr \
  --log_dir laserline_cls \
  --num_votes 5
```

### Einzeldatei-Inferenz
```bash
python predict_laserline.py \
  --file /pfad/linie.csv \
  --log_dir laserline_cls
```

---

## 2) Segmentierung (Grad-Punkte finden)

### Datenlayout
Jede Datei enthält Punktlabels:
- `x,z,label` oder
- `x,y,z,label`

```text
data/laserline_seg/
  train/*.csv
  test/*.csv
```

Labelbeispiel:
- `0 = kein Grad`
- `1 = Grad`

### Training
```bash
python train_laserline_segmentation.py \
  --data_root data/laserline_seg \
  --log_dir laserline_seg \
  --num_seg_classes 2 \
  --num_point 1024 \
  --batch_size 16 \
  --epoch 200
```

### Test
```bash
python test_laserline_segmentation.py \
  --data_root data/laserline_seg \
  --log_dir laserline_seg
```

---

## Hinweise zur Datenerfassung

- Viele **Grenzfälle** aufnehmen (sehr kleine Grade, verschiedene Prozessfenster).
- Labelqualität ist wichtiger als Modellkomplexität.
- Wenn möglich: mehrere Messungen pro Bauteilposition zur Robustheitssteigerung.
