# Laserlinien-Strategie fuer Graterkennung

## Modellmatrix

### Klassifikation

- Input: komplette Laserlinie
- Output: `mit_grat` / `ohne_grat`
- Upstream-Standardmodelle:
  - `pointnet_cls`
  - `pointnet2_cls_ssg`
  - `pointnet2_cls_msg`
- Projektoptimierte Varianten:
  - `pointnet2_cls_ssg_laserline`
  - `pointnet2_cls_msg_laserline`

### Semantic Segmentation

- Input: komplette Laserlinie
- Output pro Punkt: `grat` / `kein_grat`
- Upstream-Standardmodelle:
  - `pointnet_sem_seg`
  - `pointnet2_sem_seg`
  - `pointnet2_sem_seg_msg`
- Zusaetzlich vorhanden:
  - `laserline_sem_seg` als Legacy-/Custom-Modell

### Part Segmentation

- Fuer diesen Use Case weiterhin nicht im Scope.

## Upstream-Pin

Die sechs Standardmodelle sind auf den Commit `eb64fe0b4c24055559cea26299cb485dcb43d8dd` des Original-Repos `yanx27/Pointnet_Pointnet2_pytorch` gepinnt. Die Architektur wird lokal per Hash-Test abgesichert.

## Laserlinien-spezifische Regeln

- `y` wird fuer alle Laserlinien immer auf `0` gesetzt
- die Klassifikation bekommt unveraendert Upstream-konforme `xyz` oder `xyz + normals`
- die drei Upstream-SemSeg-Modelle bekommen ein festes `9D`-Layout:
  - `0:3` = `xyz` mit `y=0`
  - `3:6` = Null-Padding fuer fehlende RGB-Kanaele
  - `6:9` = normalisierte `xyz`
- `laserline_sem_seg` bleibt die einzige Legacy-Option, bei der `use_normals` in der Segmentierung direkt wirksam ist
- fuer `pointnet2_cls_ssg_laserline` und `pointnet2_cls_msg_laserline` wird AMP automatisch deaktiviert, weil die engen PointNet++-Neighborhood-Queries auf realen Laserlinien in Mixed Precision nicht stabil genug sind

## Aktuell validierter Stand

Der validierte Klassifikationsbenchmark auf dem aktuellen Datensatz lief erfolgreich mit:

- Training/Validation aus `data/train`
- trace-gruppiertem Split fuer `train/val`
- separatem Holdout-Test auf `data/test`

Ergebnis:

| Modell | Best epoch | Best val instance acc | Holdout test acc | Holdout macro F1 |
| --- | ---: | ---: | ---: | ---: |
| `pointnet2_cls_ssg_laserline` | 2 | 0.9863 | 0.9689 | 0.9686 |
| `pointnet2_cls_msg_laserline` | 17 | 0.9810 | 0.9941 | 0.9941 |

Aktuelle Empfehlung fuer die Linien-Klassifikation: `pointnet2_cls_msg_laserline`.

## Debugging der Datenverarbeitung

Der empfohlene Debug-Pfad ist der Viewer:

```powershell
python view_laserline_preprocessing.py --config config.yaml --file <scan.json> --mode train --output debug/preprocessing.png
```

Damit lassen sich in einem Plot pruefen:

- Rohlinie nach `y=0`
- Resampling
- Normalisierung
- Augmentation
- berechnete Normale

## Empfehlung fuer Benchmarks

### Klassifikation

1. `pointnet_cls` als einfache Baseline
2. `pointnet2_cls_ssg` als Standard-PointNet++-Variante
3. `pointnet2_cls_msg` als Multi-Scale-Vergleich

Fuer die serielle Ausfuehrung aller drei Modelle:

```powershell
python benchmark_classification_models.py --config config.yaml --benchmark_name cls_benchmark_001
```

### Semantic Segmentation

1. `pointnet_sem_seg` als Baseline
2. `pointnet2_sem_seg` als Standardmodell
3. `pointnet2_sem_seg_msg` als Multi-Scale-Vergleich

## Run-Artefakte

Jeder Lauf schreibt strukturierte Artefakte fuer Debugging und Vergleichbarkeit:

- `resolved_config.yaml`
- `history.csv`
- `best_metrics.json`
- `test_metrics.json`
- `confusion_matrix.csv`

## Operativer Plan

1. Bei vorhandenen Linienlabels zuerst Semantic Segmentation benchmarken.
2. Parallel oder danach die drei Klassifikationsmodelle auf derselben Datenbasis vergleichen.
3. Modellwahl anhand von Accuracy, mIoU, Robustheit, Fehlertypen und Laufzeit treffen.
