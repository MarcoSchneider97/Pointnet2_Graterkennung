# Laserlinien-Strategie für Graterkennung

## 1) Modellwahl

### Klassifikation
- Input: komplette Linie
- Output: `IO` / `NIO`
- Vorteil: schnelle Gesamtentscheidung
- Nachteil: keine Lokalisierung des Grats

### Semantische Segmentierung (empfohlen als Kernaufgabe)
- Input: komplette Linie
- Output pro Punkt: `Grad` / `kein Grad`
- Vorteil: Lokalisiert das Merkmal, ist besser erklärbar und prozesstauglich

### Part-Segmentierung
- Für diesen Use Case i. d. R. **nicht notwendig**.
- Mehrwert nur bei echten Objektteilen + Objektklassenkontext.

## 2) Trainingsstrategie

### First choice: From scratch
- Aufgrund starker Domänenabweichung zu Standard-3D-Datensätzen.
- Relevante Mikrogeometrie (<1 mm) ist sehr spezifisch für Sensor + Prozess.

### Alternative bei Labelmangel
- In-domain Vortraining auf ungelabelten Laserlinien (self-supervised) und danach Fine-Tuning.
- Externes ModelNet/ShapeNet-Pretraining nur als optionaler Benchmark, nicht als Standardpfad.

## 3) Operativer Plan

1. Segmentierungsdatensatz aufbauen (`x,z,label`)
2. Segmentierungsmodell trainieren und evaluieren (mIoU + Confusion Matrix)
3. Qualitätsmetrik aus Segmentierung ableiten (z. B. Burr-Länge, Max-Höhe in Burr-Bereich)
4. Optional zusätzliche Linien-Klassifikation als zweite Entscheidungsebene
