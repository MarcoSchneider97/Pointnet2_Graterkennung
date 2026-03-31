# Laserline PointNet Project

Dieses Repository enthaelt ein professionell konfiguriertes Python-Projekt fuer die Graterkennung auf Laserlinien mit **Klassifikation** und **Semantic Segmentation**. Die Standardmodelle sind auf den gepinnten Upstream-Stand `yanx27/Pointnet_Pointnet2_pytorch@eb64fe0b4c24055559cea26299cb485dcb43d8dd` ausgerichtet. Die Laserlinien-spezifischen Anpassungen passieren ausschliesslich in Datenaufbereitung, Input-Packing, Konfiguration und Skriptlogik.

## Modellmatrix

### Klassifikation

- `pointnet_cls`
- `pointnet2_cls_ssg`
- `pointnet2_cls_msg`
- `pointnet2_cls_ssg_laserline` als projektoptimierte SSG-Variante
- `pointnet2_cls_msg_laserline` als projektoptimierte MSG-Variante

### Semantic Segmentation

- `pointnet_sem_seg`
- `pointnet2_sem_seg`
- `pointnet2_sem_seg_msg`
- `laserline_sem_seg` als Legacy-/Custom-Option

Nicht Teil dieses Schritts:

- Part Segmentation

## Projektstruktur

```text
laserline/
  augmentation.py
  classification_split.py
  config.py
  dataset.py
  geometry.py
  io.py
  model_registry.py
  preprocessing.py
  reporting.py
  run_dirs.py
  segmentation_dataset.py

models/
  laserline_sem_seg.py
  pointnet_cls.py
  pointnet_sem_seg.py
  pointnet2_cls_msg_laserline.py
  pointnet_utils.py
  pointnet2_cls_msg.py
  pointnet2_cls_ssg_laserline.py
  pointnet2_cls_ssg.py
  pointnet2_sem_seg.py
  pointnet2_sem_seg_msg.py
  pointnet2_utils.py

tests/
  test_classification_cli.py
  test_classification_data.py
  test_model_variants.py
  test_segmentation_cli.py
  test_tooling_cli.py
  test_upstream_parity.py

view_laserline_preprocessing.py
benchmark_classification_models.py
config.yaml
runtime_bootstrap.py
```

## Datenlayout

### Klassifikation

```text
data/
  train/
    mit_grat/
      bauteil1/
      bauteil2/
    ohne_grat/
      bauteil1/
      bauteil2/
  test/
    mit_Grat/
      *.json
    ohne_Grat/
      *.json
```

- `train` wird beim Training intern in `train + val` gesplittet
- der Split erfolgt gruppiert nach `Trace...`
- `test` bleibt ein echter Holdout

### Semantic Segmentation

```text
data/
  laserline_seg/
    train/
      *.csv|*.txt|*.xyz|*.npy
    test/
      *.csv|*.txt|*.xyz|*.npy
```

Unterstuetzte Punktformate:

- `x,z,label`
- `x,y,z,label`

## Laserlinien-Preprocessing

Fuer alle Laserlinien gilt durchgaengig:

- `y` wird immer auf `0` gesetzt, auch wenn Quelldaten bereits eine `Y`-Spalte oder ein `Y`-Array enthalten
- Klassifikation nutzt Upstream-konforme `xyz` oder `xyz + normals`
- Upstream-SemSeg-Modelle nutzen ein festes `9D`-Layout:
  - `0:3` = `xyz` mit `y=0`
  - `3:6` = Null-Padding fuer fehlende RGB-Kanaele
  - `6:9` = normalisierte `xyz`
- `laserline_sem_seg` bleibt als Legacy-Modell mit `xyz` bzw. `xyz + normals` verfuegbar

## Konfiguration

Die zentrale Steuerung liegt in [config.yaml](config.yaml).

Wichtige Bereiche:

- `classification.train_root`
- `classification.test_root`
- `classification.training.model`
- `classification.training.augmentation`
- `classification.training.normals`
- `segmentation.data_root`
- `segmentation.feature_layout`
- `segmentation.force_zero_y`
- `segmentation.training.model`
- `segmentation.training.normals`
- `runtime.device`

Gueltige Modellnamen:

- Klassifikation: `pointnet_cls`, `pointnet2_cls_ssg`, `pointnet2_cls_msg`
- zusaetzlich projektoptimiert: `pointnet2_cls_ssg_laserline`, `pointnet2_cls_msg_laserline`
- Segmentierung: `pointnet_sem_seg`, `pointnet2_sem_seg`, `pointnet2_sem_seg_msg`, `laserline_sem_seg`

Standards:

- Klassifikation: `pointnet2_cls_ssg`
- Segmentierung: `pointnet2_sem_seg`

Wichtige Untergrenzen fuer `num_point`:

- `pointnet2_cls_msg`: mindestens `128`
- `pointnet2_cls_ssg`, `pointnet2_sem_seg`, `pointnet2_sem_seg_msg`, `laserline_sem_seg`: mindestens `32`

## Einrichtung

```powershell
conda create -n SenRob python=3.11 pip -y
conda activate SenRob
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Die Skripte bootstrappen sich danach automatisch in die passende `SenRob`-Runtime, falls versehentlich das falsche Python gestartet wurde.

Fuer `pointnet2_cls_ssg_laserline` und `pointnet2_cls_msg_laserline` wird AMP bei Bedarf automatisch deaktiviert. Die engeren PointNet++-Neighborhood-Queries sind auf echten Laserlinien in Mixed Precision nicht stabil genug.

## Viewer

Zum Debuggen der Datenaufbereitung gibt es einen Matplotlib-Viewer:

```powershell
python view_laserline_preprocessing.py --config config.yaml --file data/train/mit_grat/bauteil1/example.json --mode train --output debug/preprocessing.png
```

Stichprobe aus mehreren Linien nacheinander als Serie speichern:

```powershell
python view_laserline_preprocessing.py --config config.yaml --split train --count 20 --shuffle --seed 42 --mode train --output debug/preprocessing_batch
```

Der Plot zeigt:

- Rohdaten nach erzwungenem `y=0`
- Resampling
- Normalisierung
- augmentierte Linie
- finale Normale als Pfeile

Die Normalenberechnung ist ueber die Config steuerbar, unter anderem mit:

- `smoothing_window`
- `tangent_span`
- `max_neighbor_angle_degrees`
- `enforce_same_direction`

`--mode train` nutzt die echte Augmentation aus `config.yaml`, `--mode eval` den nicht augmentierten Pfad.

## Klassifikation

Training:

```powershell
python train_laserline_classification.py --config config.yaml
```

Test:

```powershell
python test_laserline_classification.py --config config.yaml --log_dir laserline_pointnet2
```

Einzeldatei-Inferenz:

```powershell
python predict_laserline.py --config config.yaml --log_dir laserline_pointnet2 --file data/test/mit_Grat/scan.json
```

Benchmark aller drei Klassifikationsmodelle:

```powershell
python benchmark_classification_models.py --config config.yaml --benchmark_name cls_benchmark_001
```

Der Runner startet nacheinander:

- `pointnet_cls`
- `pointnet2_cls_ssg`
- `pointnet2_cls_msg`

Die modellabhaengigen Trainingsparameter dafuer liegen in `classification.benchmark.profiles` in [config.yaml](config.yaml).

Projektoptimierte Laserline-Varianten kannst du gezielt so benchmarken:

```powershell
python benchmark_classification_models.py --config config.yaml --benchmark_name laserline_tuned --models pointnet2_cls_ssg_laserline,pointnet2_cls_msg_laserline
```

Validierter Stand auf dem aktuellen Datensatz:

- Training/Validation aus `data/train` mit trace-gruppiertem Split
- Holdout-Test auf `data/test`
- AMP fuer beide Laserline-PointNet++-Varianten automatisch deaktiviert

| Modell | Best epoch | Best val instance acc | Holdout test acc | Holdout macro F1 |
| --- | ---: | ---: | ---: | ---: |
| `pointnet2_cls_ssg_laserline` | 2 | 0.9863 | 0.9689 | 0.9686 |
| `pointnet2_cls_msg_laserline` | 17 | 0.9810 | 0.9941 | 0.9941 |

Aktuelle Empfehlung fuer die Klassifikation auf der vorhandenen Laserlinien-Datenbasis: `pointnet2_cls_msg_laserline`.

## Semantic Segmentation

Training:

```powershell
python train_laserline_segmentation.py --config config.yaml
```

Test:

```powershell
python test_laserline_segmentation.py --config config.yaml --log_dir laserline_pointnet2_sem_seg
```

## Upstream-Treue und Laserlinien-Anpassung

Die Architekturen wurden nicht neu entworfen. Die Anpassungen an den Use Case beschraenken sich auf:

- `y=0` fuer Laserlinien
- Integration in die lokale Config- und Datenpipeline
- Upstream-9D-Input-Packing fuer die drei Standard-SemSeg-Modelle
- Snapshot der verwendeten Modell- und Utility-Dateien im Experimentordner
- strukturierte Run-Artefakte fuer Training und Evaluation

Die Upstream-Paritaet der Standardmodelle wird lokal per Hash-Test gegen den gepinnten Commit abgesichert.

## Run-Artefakte

Jeder Trainingslauf schreibt strukturierte Artefakte in seinen Experimentordner:

- `resolved_config.yaml`
- `history.csv`
- `best_metrics.json`
- `checkpoints/best_model.pth`

Evaluationslaeufe schreiben zusaetzlich:

- `test_metrics.json`
- `confusion_matrix.csv`

Benchmark-Laeufe schreiben zusaetzlich:

- `benchmark.log`
- `summary.json`
- `summary.csv`

## Tests

Die Tests decken jetzt ab:

- JSON-Loader und Klassenkanonisierung fuer die Klassifikation
- `Trace`-basierter `train/val`-Split
- erzwungenes `y=0`
- Upstream-Hash-Paritaet fuer die sechs Standardmodelle und Utilities
- End-to-End-Smoke-Tests fuer alle drei Klassifikationsmodelle
- End-to-End-Smoke-Tests fuer alle vier Segmentierungsoptionen
- Forward-/Shape-Smoke-Tests fuer alle Modellvarianten
- Viewer- und Benchmark-CLI-Smoke-Tests

Ausfuehren:

```powershell
python -m pytest -q
```
