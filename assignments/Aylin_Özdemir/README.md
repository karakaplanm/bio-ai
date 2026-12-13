# Heparanase (CHEMBL4621) QSAR Virtual Screening & Flavonoid Prediction

Machine learning (QSAR) models and virtual screening scripts used to evaluate the inhibitory potential of flavonoids, marine polysaccharides, and alternative small molecules against human Heparanase.

## Repository Structure
- massive_virtual_screening.py: High-throughput virtual screening (HTVS) pipeline using ChEMBL data and RDKit.
- flavonoid_test.py: Activity prediction script for flavonoid derivatives.
- marine_test.py & alternative_compounds_test.py: Screening scripts for marine polysaccharides and alternative compounds.
- merge_predictions.py: Combines prediction outputs into a unified master dataset.

## Installation & Usage
Install dependencies:
pip install -r requirements.txt

Run prediction:
python flavonoid_test.py
