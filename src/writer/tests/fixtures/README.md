# Writer test vault (fixture)

Not real reproduction output. Formats follow the teammates' branches:

- `Papers/<slug>/md/<slug>.md`: Ece's OCR notes (`origin/ocr_pipeline`). PaperBench is a trimmed
  copy of her real note. Cutout is hand-made in her format, body only from quotes in Mert's spec.
  CORE-Bench is left out: its path is longer than Windows' 260-character limit.
- `Papers/cutout.md`, `Claims/`, `Runs/`, `Unknowns/`: copied unchanged from Mert's golden test
  fixtures (`origin/reprodction_pipeline:reproducer/tests/fixtures/vault_cutout/`). Their
  reproduced numbers are fixture values, not real runs.
- `Summaries/`: Emre's prototype summary format (`origin/obsidian`); the folder name is assumed.
