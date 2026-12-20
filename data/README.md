# Data

The shared dataset is the official English text of **the Constitution of India**.

```bash
python data/download.py
```

This saves `data/constitution_of_india.pdf`. The default source is the Lok Sabha (Parliament of India) Digital Library;
you can pass any other copy's URL, e.g. one from the Legislative Department (https://legislative.gov.in/constitution-of-india/).

The PDF is git-ignored to keep the repo small.
