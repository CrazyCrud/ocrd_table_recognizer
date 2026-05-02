# OCR-D extension to reconstruct table structures

> ocrd_table_recognizer is an OCR‑D module that tries to conduct table structures by combining column as well as text line detection results.

**TextLine** as well as column elements (**TextRegion with the custom attribute set to "column"**) can be generated using the [YOLO extension of OCRD-D](https://github.com/CrazyCrud/ocrd_yolo).
       
_Disclaimer_: Work in progeress

## Installation

```commandline
pip install .
```     

Or install via Docker:
```
- docker compose build
- docker-compose run ocrd-table-recognizer
```
For CPU only:
```
- docker compose build ocrd-table-recognizer-cpu
- docker-compose run ocrd-table-recognizer-cpu
```    

## Quick Start

```commandline
ocrd-table-recognizer \
  -I OCR-D-SEG-COLUMN,OCR-D-SEG-TEXTLINE \
  -O OCR-D-SEG-TABLE-CELLS \
  -p '{"k":3}'
```
