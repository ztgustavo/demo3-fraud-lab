# 💳 Lab Interativo — Demo 3: Detecção de Fraude e o Perigo dos 100%

Interface web interativa criada como material complementar de estudo para a **Demo 3** da disciplina **Artificial Intelligence & Robotics Trends** (MBA em Cyber Security — FIAP, turma 11SEGR).

> **Créditos e Referência Original**  
> Este projeto é derivado do material aberto do **Prof. Dr. Ahirton Lopes**:  
> 🔗 [ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends)  
> Notebook de origem: [`Notebooks/Demo3_Fraud_Detection.ipynb`](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo3_Fraud_Detection.ipynb)

---

## O que você pode experimentar no Lab

- **4 Presets (os 3 Atos da aula + Árvore balanceada):**
  1. `Ato 1: Com vazamento (100%!)` — mostra por que 100% de acerto é sinal de alerta (*data leakage*).
  2. `Ato 2: Sem vazamento (Modelo burro)` — acurácia de ~98,5% com **0% de recall**.
  3. `Ato 3: Balanceado (LR)` — `class_weight="balanced"` eleva o recall para ~97% ao custo de milhares de alarmes falsos.
  4. `Extra: Árvore Balanceada` — compara Regressão Logística, Árvore de Decisão e Random Forest.
- **Raio-X do Vazamento (*Data Leakage*):** tabela Min/Max por classe revelando o atalho `accountAgeDays == 1`.
- **Calculadora de Custo Financeiro ao vivo:** defina o custo de 1 fraude perdida (FN) vs 1 alarme falso (FP) e descubra qual limiar minimiza o prejuízo total.
- **Simulador de Nova Transação:** monte transações personalizadas e veja a probabilidade de fraude estimada em tempo real.

---

## Como rodar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratuito no Streamlit Community Cloud (sem cartão)

1. Acesse [share.streamlit.io](https://share.streamlit.io/) e entre com sua conta do GitHub.
2. Clique em **Create app** → selecione este repositório → arquivo principal `app.py` → **Deploy**.

---

## Dados e Licença

- **Base de dados:** `payment_fraud.csv` (Kaggle `pwnpen/payment`), carregada automaticamente a partir de `Datasets/payment_fraud.csv` do repositório da disciplina ([ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends)).
- **Licença do código:** MIT (veja [LICENSE](LICENSE)).
