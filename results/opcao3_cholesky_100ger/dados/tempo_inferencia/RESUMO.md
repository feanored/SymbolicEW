# Tempo de inferência (1,000,000 galáxias, mediana de 5 repetições)

| Caminho | Tempo (s) | µs por galáxia |
|---|---|---|
| 14 equações, NumPy | 1.15 | 1.15 |
| 14 estimadores, pyoperon predict | 0.99 | 0.99 |
| Montar L e sortear μ + L z | 0.20 | 0.20 |
| **Total (NumPy + sorteio)** | **1.35** | **1.35** |
| Random Forest (4 regressores), 1 thread | 82.56 | 82.56 |
| Random Forest, 12 threads | 15.19 | 15.19 |

Diferença máxima NumPy vs pyoperon: 3.5e-06. Tamanho: RF 480 MB (compactado);
14 pickles do Operon 30 kB. CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD.
O RF é determinístico (só a média); o gerador inclui o sorteio.
