# WS8 CI + VPS + bench  (.github/, bench/, notebooks/)
Goal: CI matrix Win/Linux; Kaggle/Colab notebooks that build Cautreo, fetch approved models (<= 8B), dump HF reference logits into bench/vectors, run llama.cpp baseline on the same runner; results as JSON; model/trace data stored on Drive/HF, not in git.
Gate: one command reproduces every published number.
