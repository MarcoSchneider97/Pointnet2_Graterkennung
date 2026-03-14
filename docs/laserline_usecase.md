# PointNet++ Anpassung für Lasertriangulations-Linien (Keramik-Gradklassifikation)

## Zielbild
- **Input je Scanlinie:** Messpunkte in `X` und `Z`.
- **Klassifikation je Linie:** `IO` (kein Grad) vs. `NIO` (Grad / Materialüberschuss).
- **Netz:** PointNet++ Klassifikation (`pointnet2_cls_ssg`) mit 6D Features `XYZ + Normalen`.

## Technische Abbildung des Use Cases
1. **2D-Messlinie -> 3D-Punktwolke:**
   - `x` bleibt `x`
   - `z` bleibt `z`
   - `y` wird auf `0` gesetzt
2. **Normalenschätzung entlang der Linie:**
   - Tangente aus Nachbarschaftsdifferenzen
   - Normalvektor in XZ-Ebene als Rotation der Tangente
3. **Featurevektor pro Punkt:** `[x, y, z, nx, ny, nz]`
4. **Fixed-Size Eingabe für PointNet++:** Arc-Length-Resampling auf `num_point` Punkte.

## Warum diese Abbildung funktioniert
- PointNet++ nutzt lokale Nachbarschaften (Set Abstraction), daher sind die durch Grad verursachten lokalen Formabweichungen (z. B. kleine Peaks/Schultern) lernbar.
- Auch bei 1D-Profilen in 3D-Raum ist die Pipeline gültig, solange Geometrie konsistent und normalisiert vorliegt.

## Datensatzempfehlung
- Klassenordner sauber trennen: `IO/` und `NIO/`.
- Möglichst ähnliche Prozessbedingungen in beiden Klassen (Belichtung, Vorschub, Sensorabstand), damit das Netz wirklich den Grad lernt.
- Auf Klassenbalance achten.

## Trainingshinweise
- Startkonfiguration:
  - Modell: `pointnet2_cls_ssg`
  - `num_point`: 1024
  - `batch_size`: 32 (bei großer GPU erhöhen)
  - `epoch`: 200
- Bei starker Überanpassung: mehr Daten, leichte Geometrieaugmentation, ggf. Early Stopping.

## RTX-5090-Hinweise
- Skripte laufen automatisch auf CUDA, wenn verfügbar.
- Höhere Batch-Größen und mehr Worker i. d. R. möglich.
- Persistente Datenablage (NVMe) verbessert I/O bei vielen Einzeldateien.

## Dateien im Repo
- `data_utils/LaserLineDataLoader.py`: Einlesen, Resampling, Normierung, Normalen.
- `data_utils/prepare_laserline_dataset.py`: Split-Generierung.
- `train_laserline_classification.py`: Training.
- `test_laserline_classification.py`: Evaluation.
