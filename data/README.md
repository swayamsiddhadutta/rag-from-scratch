# Data

The shared dataset is the official English text of **the Constitution of India**.

```bash
python data/download.py
```

This saves `data/constitution_of_india.pdf`. The default source is the Legislative Department, Ministry of Law & Justice
("The Constitution of India 2026 (English Version)", about 400 pages). If that link moves, pass any other copy's URL:

```bash
python data/download.py <direct-pdf-url>
```

Another official copy is in the Lok Sabha (Parliament of India) Digital Library: https://eparlib.sansad.in/bitstream/123456789/2982247/1/29-05-27_Constitution_English_Final.pdf
(it is not reachable from every network).

The PDF is git-ignored to keep the repo small.
