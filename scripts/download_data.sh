#!/bin/bash
set -e

DATA_DIR="./data/raw"
URL="https://files.grouplens.org/datasets/movielens/ml-100k.zip"

echo "📥 Descargando MovieLens 100K..."
mkdir -p "$DATA_DIR"
curl -L "$URL" -o /tmp/ml-100k.zip
unzip -o /tmp/ml-100k.zip -d /tmp/
cp /tmp/ml-100k/* "$DATA_DIR/"
rm /tmp/ml-100k.zip

echo "✅ Dataset descargado en $DATA_DIR"
echo "Archivos:"
ls -lh "$DATA_DIR"
