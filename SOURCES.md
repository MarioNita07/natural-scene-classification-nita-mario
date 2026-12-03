# Sources

Where each piece of code comes from, what was taken and what was changed.
This file is the basis for the contributions table in Section 3 of the report.

| File / part | Source | What was taken | What I changed or wrote | Why |
| `notebooks/main.ipynb`: Drive mount and unzip | Google Colab docs, "External data: Local Files, Drive, Sheets, and Cloud Storage" (https://colab.research.google.com/notebooks/io.ipynb) | The `drive.mount()` call | Extraction to Colab's local disk, skip if already extracted, image count check | Reading images from local disk is much faster than from Drive |