# X post draft — Halo final submission (NOT posted yet)

Shipped my @WhiteCircleAI Halo Competition entry: I fine-tuned Google's
CellGemma with Halo's trainer to predict drug response in PANC-1, a KRAS
G12D pancreatic cancer line. On held-out drugs it never saw: base model
0.019 → tuned 0.186 Pearson Δ. It does not transfer to a second cell line,
and the writeup says so. 🧬

(Attach: writeup link once the Hugging Face Space is live. Numbers:
governing eval-v2 protocol, 201 held-out rows, 3 seeds per side,
mean-shift baseline 0.055.)
