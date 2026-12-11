"""Regenera, em inglês, o diagrama BPT do ajuste independente (um Operon por linha).

Lê as previsões já salvas por A-CompareSR.py (results/compare_sr/amostras_Operon.csv),
sem retreinar nada, e refaz o conjunto de validação com o mesmo split daquele script
(30%, random_state=4321). Usado no Apêndice B do artigo (resposta a R1-8 e R2-Q6.2).

Uso: python K-FiguraAjusteIndependente.py
"""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from metricas_plots import PlotsMetricas, T, F

SAIDA = Path("results/compare_sr/bpt_Operon_independente_en.png")
ARTIGO = Path("../Artigo-A-C-2026-1/res/bpt_independente_operon.png")

p = PlotsMetricas()
features = [F.azmass.value, F.atflux.value, F.mass.value]
targets = [T.nii.value, T.ha.value, T.oiii.value, T.hb.value]

# Conjunto de validação idêntico ao de A-CompareSR.py
df = pd.read_csv("dados/ariel_limpo_log10.csv.gz", compression="gzip")
_, valid = train_test_split(df[features + targets], test_size=0.3, random_state=4321)

prev = pd.read_csv("results/compare_sr/amostras_Operon.csv")
print(f"Validação: {len(valid)} galáxias; previsões salvas: {len(prev)}")

p.show_bpt(
    prev,
    title="independent single-target Operon fits",
    densities=True,
    show=False,
    known_x=valid[T.nii.value] - valid[T.ha.value],
    known_y=valid[T.oiii.value] - valid[T.hb.value],
)

# Rótulos adequados a previsões determinísticas (não são amostras)
ax = plt.gca()
trocas = {
    "Sampled Set": "Independent predictions",
    "Density levels (Samples)": "Density levels (predictions)",
}
for txt in ax.get_legend().get_texts():
    txt.set_text(trocas.get(txt.get_text(), txt.get_text()))

SAIDA.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(SAIDA, dpi=200, bbox_inches="tight")
plt.close()
shutil.copyfile(SAIDA, ARTIGO)
print(f"Salvo: {SAIDA} e {ARTIGO}")
