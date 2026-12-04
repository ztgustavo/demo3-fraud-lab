"""
Laboratório Interativo — Demo 3: Detecção de Fraude em Pagamentos (o que 100% esconde)
MBA Cyber Security (FIAP) — AI & Robotics Trends

Pronto para deploy gratuito no Streamlit Community Cloud (share.streamlit.io).
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA_URL = (
    "https://raw.githubusercontent.com/ahirtonlopes/"
    "AI-and-Robotics-Trends/main/Datasets/payment_fraud.csv"
)


def find_or_download_dataset() -> Path:
    here = Path(__file__).resolve().parent
    parents = here.parents
    candidates = [
        here / "payment_fraud.csv",
        here / "Datasets" / "payment_fraud.csv",
        parents[2] / "Datasets" / "payment_fraud.csv" if len(parents) >= 3 else here / "payment_fraud.csv",
        Path("/tmp/payment_fraud.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    target = Path("/tmp/payment_fraud.csv")
    urllib.request.urlretrieve(DATA_URL, target)
    return target


@st.cache_data(show_spinner="Carregando base de transações (payment_fraud.csv)...")
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(find_or_download_dataset())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_frauds": int(tp + fn),
        "total_normal": int(tn + fp),
    }


@st.cache_resource(max_entries=16, show_spinner="Treinando modelo antifraude...")
def train_model_cached(
    model_type: str,
    include_account_age: bool,
    include_pm_age: bool,
    include_pm_type: bool,
    balanced: bool,
    stratify: bool,
    test_size: float,
    max_depth: int,
    c_val: float,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = load_dataset()

    drop_cols = ["label"]
    if not include_account_age:
        drop_cols.append("accountAgeDays")
    if not include_pm_age:
        drop_cols.append("paymentMethodAgeDays")

    work = df.copy()
    if include_pm_type:
        work = pd.get_dummies(work, columns=["paymentMethod"], dtype=float)
    else:
        drop_cols.append("paymentMethod")

    X = work.drop(columns=drop_cols)
    y = work["label"].to_numpy()
    feature_cols = list(X.columns)

    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )

    cw = "balanced" if balanced else None
    depth_val = None if max_depth <= 0 else int(max_depth)
    if model_type == "lr":
        modelo = LogisticRegression(C=c_val, max_iter=1000, class_weight=cw, random_state=seed)
    elif model_type == "dt":
        modelo = DecisionTreeClassifier(max_depth=depth_val, class_weight=cw, random_state=seed)
    else:
        modelo = RandomForestClassifier(
            n_estimators=100,
            max_depth=depth_val,
            class_weight=cw,
            random_state=seed,
            n_jobs=2,
        )

    modelo.fit(X_train, y_train)
    probs_test = modelo.predict_proba(X_test)[:, 1]
    baseline = compute_metrics(y_test, np.zeros_like(y_test))

    thresholds = [round(t, 2) for t in np.linspace(0.05, 0.95, 19)]
    curve = []
    for t in thresholds:
        mt = compute_metrics(y_test, (probs_test >= t).astype(int))
        curve.append({
            "threshold": t,
            "recall": mt["recall"],
            "precision": mt["precision"],
            "fn": mt["fn"],
            "fp": mt["fp"],
            "tp": mt["tp"],
        })

    # Importância das variáveis:
    # Na LR sem StandardScaler, ranquear |coef| bruto engana (escalas diferentes + dummies colineares).
    # Multiplicar coef × std(X_train) coloca o impacto de cada variável na mesma escala (1 desvio-padrão).
    if model_type == "lr":
        stds = X_train.std(ddof=0).to_numpy()
        signed = modelo.coef_[0]
        std_effect = signed * stds
        imp_df = pd.DataFrame({
            "Variável": feature_cols,
            "Efeito padron. (1σ)": [round(float(v), 3) for v in std_effect],
            "Força (|1σ|)": [round(float(abs(v)), 3) for v in std_effect],
            "Peso bruto": [round(float(v), 3) for v in signed],
        }).sort_values("Força (|1σ|)", ascending=False)
    else:
        imp_vals = modelo.feature_importances_
        imp_df = pd.DataFrame({
            "Variável": feature_cols,
            "Importância (%)": [round(float(v) * 100.0, 2) for v in imp_vals],
        }).sort_values("Importância (%)", ascending=False)

    return {
        "modelo": modelo,
        "feature_cols": feature_cols,
        "y_test": y_test,
        "probs_test": probs_test,
        "baseline": baseline,
        "curve": pd.DataFrame(curve),
        "importance": imp_df,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stats": {
            "total_rows": len(df),
            "total_frauds": int(df["label"].sum()),
            "pct_frauds": float(df["label"].mean()),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_pct": float(y_train.mean()),
            "test_pct": float(y_test.mean()),
        },
    }


@st.cache_data(max_entries=16, show_spinner="Rodando validação cruzada 5-fold (Exercício 2)...")
def run_cv5_cached(
    model_type: str,
    include_account_age: bool,
    include_pm_age: bool,
    include_pm_type: bool,
    balanced: bool,
    max_depth: int,
    c_val: float,
    seed: int,
) -> dict[str, Any]:
    df = load_dataset()
    drop_cols = ["label"]
    if not include_account_age:
        drop_cols.append("accountAgeDays")
    if not include_pm_age:
        drop_cols.append("paymentMethodAgeDays")
    work = df.copy()
    if include_pm_type:
        work = pd.get_dummies(work, columns=["paymentMethod"], dtype=float)
    else:
        drop_cols.append("paymentMethod")
    X = work.drop(columns=drop_cols)
    y = work["label"].to_numpy()
    cw = "balanced" if balanced else None
    depth_val = None if max_depth <= 0 else int(max_depth)
    if model_type == "lr":
        est = LogisticRegression(C=c_val, max_iter=1000, class_weight=cw, random_state=seed)
    elif model_type == "dt":
        est = DecisionTreeClassifier(max_depth=depth_val, class_weight=cw, random_state=seed)
    else:
        est = RandomForestClassifier(n_estimators=100, max_depth=depth_val, class_weight=cw, random_state=seed, n_jobs=2)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores_rec = cross_val_score(est, X, y, cv=cv, scoring="recall")
    scores_prec = cross_val_score(est, X, y, cv=cv, scoring="precision")
    return {
        "recall_folds": [round(float(s) * 100, 1) for s in scores_rec],
        "recall_mean": float(scores_rec.mean()),
        "recall_std": float(scores_rec.std()),
        "prec_mean": float(scores_prec.mean()),
        "prec_std": float(scores_prec.std()),
    }


def predict_single_tx(
    modelo: Any,
    feature_cols: list[str],
    tx: dict[str, Any],
) -> float:
    row = {col: 0.0 for col in feature_cols}
    for k in ("accountAgeDays", "numItems", "localTime", "paymentMethodAgeDays"):
        if k in row:
            row[k] = float(tx[k])
    pm_col = f"paymentMethod_{tx['paymentMethod']}"
    if pm_col in row:
        row[pm_col] = 1.0
    X_new = pd.DataFrame([row], columns=feature_cols)
    return float(modelo.predict_proba(X_new)[0, 1])


def plot_confusion_matrix(m: dict[str, Any]):
    mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    labels_txt = [
        [f"{m['tn']:,}\n(Normal OK)", f"{m['fp']:,}\n(Alarme falso)"],
        [f"{m['fn']:,}\n(Fraude passou!)", f"{m['tp']:,}\n(Fraude pega!)"],
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Prev: Normal", "Prev: Fraude"], color="#e6edf7", fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Real: Normal", "Real: Fraude"], color="#e6edf7", fontsize=9)
    for r in range(2):
        for c in range(2):
            bg_val = mat[r, c] / max(mat.max(), 1)
            txt_color = "#f8fafc" if bg_val > 0.55 else "#0f172a"
            if r == 1 and c == 0:
                txt_color = "#ffe4e6" if bg_val > 0.55 else "#be123c"
            ax.text(c, r, labels_txt[r][c], ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return fig


def plot_tradeoff_curve(curve: pd.DataFrame, current_threshold: float):
    fig, ax = plt.subplots(figsize=(5.1, 3.5))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    ax.plot(curve["threshold"], curve["recall"] * 100, marker="o", markersize=4, color="#4ade80", linewidth=2.2, label="Recall (fraudes pegas)")
    ax.plot(curve["threshold"], curve["precision"] * 100, marker="o", markersize=4, color="#38bdf8", linewidth=2.2, label="Precision (alertas reais)")
    ax.axvline(current_threshold, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Limiar atual ({current_threshold:.2f})")
    ax.set_xlim(0.03, 0.98)
    ax.set_ylim(-2, 106)
    ax.set_xlabel("Limiar de decisão (Threshold)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("%", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return fig


def plot_cost_curve(curve: pd.DataFrame, cost_fn: float, cost_fp: float, current_threshold: float, best_t: float):
    costs = curve["fn"] * cost_fn + curve["fp"] * cost_fp
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    ax.plot(curve["threshold"], costs / 1000.0, marker="o", markersize=4, color="#fbbf24", linewidth=2.3, label="Prejuízo total (R$ mil)")
    ax.axvline(current_threshold, color="#38bdf8", linestyle="--", linewidth=1.6, label=f"Limiar atual ({current_threshold:.2f})")
    ax.axvline(best_t, color="#4ade80", linestyle=":", linewidth=2.0, label=f"Menor custo ({best_t:.2f})")
    ax.set_xlabel("Limiar de decisão (Threshold)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Prejuízo no teste (R$ mil)", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return fig


def default_config() -> dict[str, Any]:
    return {
        "model_type": "lr",
        "include_account_age": True,
        "include_pm_age": True,
        "include_pm_type": True,
        "balanced": False,
        "stratify": True,
        "test_size": 0.20,
        "max_depth": 5,
        "c_val": 1.0,
        "seed": 42,
    }


def sync_form_widgets(cfg: dict[str, Any]) -> None:
    for k, v in cfg.items():
        st.session_state[f"f_{k}"] = v


def init_state() -> None:
    if "applied" not in st.session_state:
        st.session_state.applied = default_config()
        sync_form_widgets(st.session_state.applied)
    if "threshold" not in st.session_state:
        st.session_state.threshold = 0.50
    if "cost_fn" not in st.session_state:
        st.session_state.cost_fn = 2000
    if "cost_fp" not in st.session_state:
        st.session_state.cost_fp = 100
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_sig" not in st.session_state:
        st.session_state.last_sig = None


def apply_preset(n: int) -> None:
    cfg = dict(st.session_state.applied)
    cfg.update({
        "include_pm_age": True,
        "include_pm_type": True,
        "stratify": True,
        "test_size": 0.20,
        "max_depth": 5,
        "c_val": 1.0,
        "seed": 42,
    })
    st.session_state.threshold = 0.50
    if n == 1:
        cfg.update({"model_type": "lr", "include_account_age": True, "balanced": False})
    elif n == 2:
        cfg.update({"model_type": "lr", "include_account_age": False, "balanced": False})
    elif n == 3:
        cfg.update({"model_type": "lr", "include_account_age": False, "balanced": True})
    elif n == 4:
        cfg.update({"model_type": "dt", "include_account_age": False, "balanced": True})
    st.session_state.applied = cfg
    sync_form_widgets(cfg)


def apply_form() -> None:
    st.session_state.applied = {
        "model_type": str(st.session_state.f_model_type),
        "include_account_age": bool(st.session_state.f_include_account_age),
        "include_pm_age": bool(st.session_state.f_include_pm_age),
        "include_pm_type": bool(st.session_state.f_include_pm_type),
        "balanced": bool(st.session_state.f_balanced),
        "stratify": bool(st.session_state.f_stratify),
        "test_size": float(st.session_state.f_test_size),
        "max_depth": int(st.session_state.f_max_depth),
        "c_val": float(st.session_state.f_c_val),
        "seed": int(st.session_state.f_seed),
    }


def set_optimal_threshold(best_t: float) -> None:
    st.session_state.threshold = float(best_t)


@st.dialog("📘 Guia de Estudo — Demo 3: Fraude & o Perigo dos 100%", width="large")
def show_study_guide() -> None:
    tab_flow, tab_concepts, tab_quiz = st.tabs([
        "📖 Como funciona",
        "🔑 Conceitos-chave",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### O problema real que estamos resolvendo
            Analisamos **39.221 transações de pagamento**, onde apenas **560 são fraudes (1,43%)** — um desbalanceamento **10× mais extremo** que na Demo 1 (quase 99% das compras são legítimas!).
            A Demo 3 conta uma história de detetive em **3 Atos**:

            1. **Ato 1 — A ilusão dos 100%:** treinamos Regressão Logística e Árvore de Decisão com todas as colunas e ambos acertam **100%** (zero erros!). Mas olhando o **Raio-X do Vazamento**, descobrimos que na base sintética **toda fraude tem `accountAgeDays == 1`** e toda compra normal tem `>= 2`. Uma única regra boba (`<= 1,5`) já acerta 100% — um fraudador real só esperaria 2 dias!
            2. **Ato 2 — O choque do "Modelo Burro":** ao remover a coluna que vaza (`accountAgeDays`), a acurácia continua linda (**98,5%**), mas o **Recall cai para 0,0%** (nenhuma das 112 fraudes foi pega!). Os modelos simplesmente passaram a responder "normal" para quase tudo.
            3. **Ato 3 — Balanceamento & Custo Financeiro:** ligando `class_weight="balanced"`, o Recall salta para **97,3%**, mas bloqueando **4.003 clientes inocentes** (Precision de 2,7%). Aí entra a **Calculadora de Custo Financeiro**: quem define o melhor limiar é o prejuízo real de cada tipo de erro!

            ### Roteiro sugerido para testar na página (inclui os 5 exercícios do notebook!)
            - Passe pelos **Atos 1 → 2 → 3** no topo e observe os números, o **Raio-X do Vazamento** e a Matriz de Confusão.
            - **Exercício 1 (Custo):** no **Ato 3**, teste na Calculadora de Custo a razão **20×** (R\\$ 2.000 vs R\\$ 100) e depois a razão **2×** (R\\$ 200 vs R\\$ 100) — repare que em 2× nenhum limiar vence "não usar modelo"!
            - **Exercício 2 (Separação & CV5):** desmarque/marque `stratify=y` e rode o botão de **Validação Cruzada (`cv=5`)** para checar se o Recall se sustenta em 5 partições diferentes.
            - **Exercício 3 (Outro modelo):** em *Personalizar Parâmetros*, troque para **Random Forest** com profundidade `0` (sem limite, igual ao notebook) e compare Precision × Recall.
            - **Exercício 4 (Novas transações):** teste o **Simulador de Nova Transação** no Ato 1 (troque *Idade da conta* de `1` para `2`) e no Ato 3.
            - **Exercício 5 (Trabalho final do MBA):** anote em 1 frase qual erro custa mais caro no sistema de IA que você vai propor (FN ou FP) e por quê!
            """
        )

    with tab_concepts:
        st.markdown(
            """
            - **Data Leakage (vazamento primário e secundário):** quando uma coluna entrega a resposta por atalho artificial (`accountAgeDays == 1` em 100% das fraudes). Note também um **vazamento secundário** no Raio-X: 100% das fraudes têm `paymentMethodAgeDays < 1,0` (uma conta de 1 dia não pode ter cartão cadastrado há mais de 1 dia!), explicando por que o Ato 3 ainda alcança 97% de recall (às custas de ~4.000 FP). **Regra de ouro:** 100% em segurança é sinal vermelho para investigar os dados!
            - **Baseline Trivial ("modelo burro"):** sempre chuta a classe mais frequente ("normal"). Com 1,43% de fraudes, ele já tira **98,6% de acurácia** com **0% de recall** — serve de régua mínima para saber se o modelo aprendeu algo.
            - **Pegadinha da ordem dos argumentos (`y_true, y_pred`):** no `scikit-learn`, sempre passamos `(y_verdadeiro, y_previsto)`. Se você inverter para `(y_previsto, y_verdadeiro)`, o código **não dá erro**, mas **troca silenciosamente Precision por Recall**!
            - **One-Hot Encoding (`pd.get_dummies`):** transforma categorias (`paypal`, `creditcard`, `storecredit`) em colunas `0`/`1`. *(Em produção, use `OneHotEncoder(handle_unknown="ignore")` ajustado apenas no treino.)*
            - **Estratificação (`stratify=y`) & Validação Cruzada (`cv=5`):** com apenas 1,43% de fraudes, `stratify=y` garante a mesma proporção no treino e no teste; `cross_val_score(..., scoring='recall', cv=5)` testa em 5 partições diferentes para confirmar estabilidade.
            - **F1-Score:** média harmônica entre Precision e Recall — despenca para perto de zero se **qualquer um dos dois** for muito baixo.
            - **Custo do Erro (FN × FP):** o limiar ótimo é o de **menor prejuízo total** (`FN × custo_FN + FP × custo_FP`). E atenção: se o modelo for fraco e o custo de FN for próximo ao de FP (ex.: 2×), pode ser mais barato **não bloquear automaticamente** até melhorar as features!
            - **Engenharia de Features:** sem `accountAgeDays`, no limiar 0,50 nenhum algoritmo passa de ~3,5% de precisão porque as 4 colunas restantes têm pouco sinal. Nenhum algoritmo mágico salva dados pobres!
            """
        )

    with tab_quiz:
        st.markdown("### 🧠 Teste seu entendimento *(marque uma alternativa para ver o feedback na hora)*")
        quiz_items = [
            {
                "pergunta": "Um modelo antifraude atingiu 100% de acurácia, 100% de precisão e 100% de recall no teste. Qual deve ser sua primeira reação?",
                "opcoes": [
                    "Colocar imediatamente em produção porque o resultado é perfeito",
                    "Desconfiar e investigar vazamento de dados (data leakage) ou atalho sintético nas colunas",
                    "Aumentar o conjunto de teste de 20% para 40% e aprovar se continuar 100%",
                ],
                "correta": "Desconfiar e investigar vazamento de dados (data leakage) ou atalho sintético nas colunas",
                "explicacao": "No Ato 1, 100% de acerto veio de uma regra artificial da base: toda fraude tinha accountAgeDays == 1. Mesmo aumentando o teste para 40%, o vazamento continuaria dando 100%!",
            },
            {
                "pergunta": "No Ato 2 (sem accountAgeDays), o modelo teve ~98,5–98,6% de acurácia e 0% de recall. Por que isso aconteceu?",
                "opcoes": [
                    "Porque 98,6% das transações são normais — chutar 'normal' para quase tudo dá ~98,6% de acurácia sem pegar nenhuma fraude",
                    "Porque a base de teste não tinha nenhuma fraude",
                    "Porque faltou usar One-Hot Encoding",
                ],
                "correta": "Porque 98,6% das transações são normais — chutar 'normal' para quase tudo dá ~98,6% de acurácia sem pegar nenhuma fraude",
                "explicacao": "É a armadilha do 'modelo burro' em bases extremamente desbalanceadas (só 1,43% de fraudes).",
            },
            {
                "pergunta": "Exercício 1 (razão 20×): se 1 fraude perdida custa R$ 2.000 (FN) e 1 alarme falso custa R$ 100 (FP), qual opção no Ato 3 gera MENOR prejuízo?",
                "opcoes": [
                    "Limiar 0,50 (3 FN + 4.003 FP)",
                    "Limiar 0,80 (78 FN + 257 FP)",
                    "Não usar nenhum modelo (112 FN + 0 FP)",
                ],
                "correta": "Limiar 0,80 (78 FN + 257 FP)",
                "explicacao": "Faça a conta: 0,50 = R$ 406.300; sem modelo = R$ 224.000; 0,80 = 78×2.000 + 257×100 = R$ 181.700 (economia de R$ 42,3 mil frente a não ter detector, e R$ 224,6 mil frente ao limiar 0,50!).",
            },
            {
                "pergunta": "Exercício 1 (razão 2×): e se 1 fraude custar apenas 2× mais que 1 alarme falso (R$ 200 vs R$ 100)? O que acontece com o modelo do Ato 3?",
                "opcoes": [
                    "O limiar 0,50 passa a ser o melhor",
                    "Nenhum limiar de bloqueio automático (0,05 a 0,95) vence o custo de não usar modelo — este modelo fraco não se paga nessa razão de custo",
                    "Basta aumentar a profundidade da árvore para resolver o custo",
                ],
                "correta": "Nenhum limiar de bloqueio automático (0,05 a 0,95) vence o custo de não usar modelo — este modelo fraco não se paga nessa razão de custo",
                "explicacao": "Sem modelo o custo é 112×200 = R$ 22.400; até no limiar 0,95 (106 FN + 25 FP = R$ 23.700) o prejuízo é maior! Prova que decidir o limiar inclui perguntar se o modelo atual sequer se paga.",
            },
            {
                "pergunta": "Nota técnica do notebook: o que acontece se você inverter a ordem dos argumentos e chamar precision_score(y_pred, y_test) em vez de (y_test, y_pred)?",
                "opcoes": [
                    "O scikit-learn levanta uma exceção avisando que os argumentos estão invertidos",
                    "O código roda normalmente sem erro, mas devolve o Recall no lugar da Precision!",
                    "O resultado não muda porque Precision é simétrica",
                ],
                "correta": "O código roda normalmente sem erro, mas devolve o Recall no lugar da Precision!",
                "explicacao": "Na matriz de confusão transposta, FP vira FN e vice-versa — então precision_score(y_pred, y_true) calcula TP/(TP+FN) = Recall! Erro silencioso muito comum em projetos reais.",
            },
            {
                "pergunta": "Sem 'accountAgeDays', nem Regressão Logística, nem Árvore nem Random Forest passaram de ~3,5% de precisão (no limiar 0,50, mantendo recall útil). Qual é o próximo passo real?",
                "opcoes": [
                    "Testar uma rede neural profunda nas mesmas 4 colunas fracas",
                    "Fazer engenharia de features: coletar sinais mais ricos (valor, IP/geo, dispositivo, velocidade de compras)",
                    "Voltar com o vazamento de dados sintético",
                ],
                "correta": "Fazer engenharia de features: coletar sinais mais ricos (valor, IP/geo, dispositivo, velocidade de compras)",
                "explicacao": "Nenhum algoritmo mágico salva variáveis sem poder preditivo — em segurança, dados e features melhores vencem algoritmos mais complexos.",
            },
        ]

        acertos = 0
        respondidas = 0
        for idx, q in enumerate(quiz_items, 1):
            choice = st.radio(
                f"**{idx}. {q['pergunta']}**",
                options=q["opcoes"],
                index=None,
                key=f"d3_quiz_{idx}",
            )
            if choice is not None:
                respondidas += 1
                if choice == q["correta"]:
                    acertos += 1
                    st.success(f"**✅ Correto!** {q['explicacao']}")
                else:
                    st.error(f"**❌ Quase lá!** Resposta certa: **{q['correta']}**. {q['explicacao']}")

        if respondidas > 0:
            st.info(f"**Seu placar até agora:** {acertos} de {respondidas} respondidas corretas (total: {len(quiz_items)} perguntas).")
        else:
            st.info(
                "**Para levar da Demo 3:** 100% em segurança é sinal vermelho · estratifique bases raras (`stratify=y`) · "
                "o custo financeiro do erro define o limiar."
            )


def render_app() -> None:
    st.set_page_config(
        page_title="Demo 3 — Fraude em Pagamentos e o Perigo dos 100%",
        page_icon="💳",
        layout="wide",
    )
    init_state()

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 14px;
            width: 100%;
        }
        @media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
        @media (max-width: 640px) {
            .block-container { padding-top: 1.1rem; padding-left: 0.9rem; padding-right: 0.9rem; }
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        }
        .kpi-card {
            background: #161b26; border: 1px solid #2b354b; border-radius: 10px;
            padding: 10px 12px; min-width: 0;
        }
        .kpi-lbl { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.03em; font-weight: 600; }
        .kpi-val { font-size: 1.5rem; font-weight: 700; line-height: 1.2; margin: 3px 0 2px; font-variant-numeric: tabular-nums; color: #f8fafc; }
        .kpi-val.accent { color: #38bdf8; }
        .kpi-val.good { color: #4ade80; }
        .kpi-val.bad { color: #fb7185; }
        .kpi-val.warn { color: #fbbf24; }
        .kpi-sub { font-size: 0.72rem; color: #94a3b8; line-height: 1.25; }

        .gloss-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin: 6px 0 12px; }
        @media (max-width: 1024px) { .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
        .gloss-card {
            background: #131b2e; border: 1px solid #263554; border-radius: 9px;
            padding: 8px 10px; font-size: 0.78rem; line-height: 1.32; color: #cbd5e1;
        }
        .gloss-card strong { color: #38bdf8; display: block; margin-bottom: 2px; font-size: 0.8rem; }

        .cost-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 8px 0 10px; }
        @media (max-width: 640px) { .cost-grid { grid-template-columns: minmax(0, 1fr); gap: 8px; } }
        [class*="st-key-btn_guide"] button {
            background: #172a46 !important;
            border-color: #38bdf8 !important;
            color: #e0f2fe !important;
        }
        [class*="st-key-btn_guide"] button:hover {
            background: #1e3a5f !important;
            border-color: #7dd3fc !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("💳 Lab Interativo — Demo 3: Fraude em Pagamentos (o que 100% esconde)")
    st.caption(
        "Material complementar de estudo baseado na **Aula 2 — AI & Robotics Trends** (MBA Cyber Security — FIAP), "
        "do **Prof. Dr. Ahirton Lopes** "
        "([repositório original](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) · "
        "[notebook Demo 3](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo3_Fraud_Detection.ipynb)). "
        "Siga os 3 Atos abaixo ou abra **⚙️ Personalizar Parâmetros**."
    )

    # Detecta qual preset está ativo
    ap = st.session_state.applied
    std_extra = ap["include_pm_age"] and ap["include_pm_type"]
    active_preset = None
    if std_extra and ap["model_type"] == "lr" and ap["include_account_age"] and not ap["balanced"]:
        active_preset = 1
    elif std_extra and ap["model_type"] == "lr" and not ap["include_account_age"] and not ap["balanced"]:
        active_preset = 2
    elif std_extra and ap["model_type"] == "lr" and not ap["include_account_age"] and ap["balanced"]:
        active_preset = 3
    elif std_extra and ap["model_type"] == "dt" and not ap["include_account_age"] and ap["balanced"]:
        active_preset = 4

    # 4 Presets + Guia de Estudo + Glossário (on_click, zero st.rerun!)
    b1, b2, b3, b4, b5, b6 = st.columns([1.2, 1.2, 1.15, 1.15, 1.1, 0.85])
    with b1:
        st.button(
            "Ato 1: Vazamento (100%!)",
            key="p_btn_1",
            use_container_width=True,
            type="primary" if active_preset == 1 else "secondary",
            on_click=apply_preset,
            args=(1,),
            help="Inclui accountAgeDays: acerta 100%, mas só porque toda fraude na base sintética tem exatamente 1 dia!",
        )
    with b2:
        st.button(
            "Ato 2: Sem atalho (Burro)",
            key="p_btn_2",
            use_container_width=True,
            type="primary" if active_preset == 2 else "secondary",
            on_click=apply_preset,
            args=(2,),
            help="Remove accountAgeDays sem balancear: 98,5% de acurácia, mas Recall = 0% (nenhuma fraude pega!).",
        )
    with b3:
        st.button(
            "Ato 3: Balanceado (LR)",
            key="p_btn_3",
            use_container_width=True,
            type="primary" if active_preset == 3 else "secondary",
            on_click=apply_preset,
            args=(3,),
            help="Ativa class_weight='balanced': pega ~97% das fraudes, mas dispara milhares de alarmes falsos.",
        )
    with b4:
        st.button(
            "Extra: Árvore Balanceada",
            key="p_btn_4",
            use_container_width=True,
            type="primary" if active_preset == 4 else "secondary",
            on_click=apply_preset,
            args=(4,),
            help="Troca Regressão Logística por Árvore de Decisão balanceada (max_depth=5).",
        )
    with b5:
        if st.button("📘 Guia de Estudo", key="btn_guide_d3", use_container_width=True, help="Abre resumo dos conceitos + perguntas com respostas ocultas."):
            show_study_guide()
    with b6:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra os 8 conceitos-chave da Demo 3.")

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            '<div class="gloss-grid">'
            '<div class="gloss-card"><strong>Data Leakage (Vazamento)</strong>Quando uma coluna entrega a resposta por atalho artificial (ex.: toda fraude ter conta de 1 dia). 100% em segurança é sinal vermelho!</div>'
            '<div class="gloss-card"><strong>Baseline Trivial</strong>"Modelo burro" que sempre responde a classe majoritária ("normal"). Aqui dá 98,6% de acurácia com 0% de recall.</div>'
            '<div class="gloss-card"><strong>One-Hot Encoding</strong>Transforma texto categórico (paypal, creditcard, storecredit) em colunas numéricas de 0 e 1 (pd.get_dummies).</div>'
            '<div class="gloss-card"><strong>Estratificação (stratify)</strong>Garante que a proporção minúscula de fraudes (1,43%) seja igual no treino e no teste.</div>'
            '<div class="gloss-card"><strong>Árvore de Decisão</strong>Modelo que cria regras em cascata tipo fluxograma (se X &lt;= Y...). Mais flexível, mas pode decorar ruído se muito profunda.</div>'
            '<div class="gloss-card"><strong>Random Forest</strong>Conjunto (ensemble) de muitas árvores votando juntas para reduzir erros isolados.</div>'
            '<div class="gloss-card"><strong>Custo do Erro</strong>Em antifraude, FN (chargeback) e FP (cliente bloqueado) têm custos diferentes — o limiar ideal é financeiro!</div>'
            '<div class="gloss-card"><strong>Engenharia de Features</strong>Sem boas variáveis (valor, IP, dispositivo, velocidade), nenhum algoritmo mágico salva o modelo.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Parâmetros em st.form (só treina ao clicar no botão!)
    with st.expander("⚙️ Personalizar Parâmetros (Vazamento/Features, Algoritmo e Split)", expanded=False):
        with st.form("params_form", border=False):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**1. Variáveis (Features)**")
                st.checkbox(
                    "Incluir accountAgeDays (coluna que vaza!)",
                    key="f_include_account_age",
                    help="Na base sintética, toda fraude tem accountAgeDays=1 e toda normal >=2. Desmarque para enfrentar o problema real.",
                )
                st.checkbox(
                    "Incluir paymentMethodAgeDays",
                    key="f_include_pm_age",
                    help="Idade em dias do meio de pagamento cadastrado.",
                )
                st.checkbox(
                    "Incluir paymentMethod (One-Hot Encoding)",
                    key="f_include_pm_type",
                    help="Converte paypal/storecredit/creditcard em colunas 0/1 via pd.get_dummies.",
                )

            with c2:
                st.markdown("**2. Algoritmo**")
                st.selectbox(
                    "Modelo supervisionado",
                    options=["lr", "dt", "rf"],
                    format_func=lambda x: {
                        "lr": "Regressão Logística",
                        "dt": "Árvore de Decisão",
                        "rf": "Random Forest (100 árvores)",
                    }[x],
                    key="f_model_type",
                    help="Compare modelos lineares vs árvores de decisão nos mesmos dados.",
                )
                st.checkbox(
                    'class_weight="balanced"',
                    key="f_balanced",
                    help="Compensa o desbalanceamento extremo (1,43% fraudes) fazendo errar uma fraude pesar ~70x mais!",
                )
                st.slider(
                    "Profundidade máx. (Árvore / RF — 0 = sem limite)",
                    0, 15, step=1, key="f_max_depth",
                    help="Limita quantos níveis de perguntas a árvore faz. Use 0 (sem limite = None) para reproduzir o RandomForest padrão do Exercício 3 do notebook!",
                )
                st.slider(
                    "Regularização C (Regressão Logística)",
                    0.1, 10.0, step=0.1, key="f_c_val",
                    help="Menor C = pesos menores e modelo mais conservador; maior C = ajusta mais forte aos dados de treino.",
                )

            with c3:
                st.markdown("**3. Divisão Treino / Teste**")
                st.checkbox(
                    "Divisão estratificada (stratify=y)",
                    key="f_stratify",
                    help="Mantém exatamente 1,43% de fraudes tanto no treino quanto no teste.",
                )
                st.slider(
                    "Proporção de teste", 0.10, 0.40, step=0.05, key="f_test_size",
                    help="Fatia separada para a prova final (padrão: 20%).",
                )
                st.number_input(
                    "Seed", min_value=0, max_value=9999, step=1, key="f_seed",
                    help="Fixa a aleatoriedade para que repetir o experimento dê exatamente o mesmo resultado.",
                )

            st.form_submit_button(
                "🚀 Treinar & Avaliar Modelo",
                type="primary",
                use_container_width=True,
                on_click=apply_form,
            )

    cfg = st.session_state.applied
    res = train_model_cached(
        model_type=cfg["model_type"],
        include_account_age=cfg["include_account_age"],
        include_pm_age=cfg["include_pm_age"],
        include_pm_type=cfg["include_pm_type"],
        balanced=cfg["balanced"],
        stratify=cfg["stratify"],
        test_size=cfg["test_size"],
        max_depth=cfg["max_depth"],
        c_val=cfg["c_val"],
        seed=cfg["seed"],
    )

    model_names = {"lr": "Regressão Logística", "dt": "Árvore de Decisão", "rf": "Random Forest"}
    ds = res["stats"]
    st.info(
        f"**Base:** {ds['total_rows']:,} transações (**{ds['total_frauds']}** fraudes = **{ds['pct_frauds']:.2%}**) · "
        f"Treino **{ds['train_rows']:,}** ({ds['train_pct']:.2%} fraude) / Teste **{ds['test_rows']:,}** ({ds['test_pct']:.2%} fraude) · "
        f"Modelo: **{model_names[cfg['model_type']]}** · Tempo: **{res['elapsed_sec']}s**"
    )

    # Limiar de decisão em tempo real
    threshold = st.slider(
        "Limiar de Decisão (Threshold) em Tempo Real — arraste sem retreinar!",
        min_value=0.05, max_value=0.95, step=0.05, key="threshold",
        help="Nota de corte sobre a probabilidade de fraude devolvida pelo modelo. Subir o limiar derruba os alarmes falsos, mas deixa passar mais fraudes.",
    )

    m = compute_metrics(res["y_test"], (res["probs_test"] >= threshold).astype(int))
    base = res["baseline"]

    # Histórico da sessão (inclui limiar)
    sig = (tuple(sorted(cfg.items())), round(threshold, 2))
    if st.session_state.last_sig != sig:
        st.session_state.last_sig = sig
        tag_age = "COM vazamento" if cfg["include_account_age"] else "sem accountAge"
        st.session_state.history.insert(0, {
            "Config": f"{model_names[cfg['model_type']]} · {tag_age} · {'bal' if cfg['balanced'] else 'padrão'}",
            "Limiar": f"{threshold:.2f}",
            "Acur.": f"{m['accuracy']:.1%}",
            "Recall": f"{m['recall']:.1%}",
            "Prec.": f"{m['precision']:.1%}",
            "Pegas": f"{m['tp']}/{m['total_frauds']}",
            "FP": m["fp"],
        })
        st.session_state.history = st.session_state.history[:12]

    # Grade responsiva de 6 KPIs (zero indentação para evitar <pre>!)
    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-lbl">Acurácia</div><div class="kpi-val accent">{m["accuracy"]:.1%}</div><div class="kpi-sub">Baseline burro: {base["accuracy"]:.1%}</div></div>'
        f'<div class="kpi-card"><div class="kpi-lbl">Recall</div><div class="kpi-val good">{m["recall"]:.1%}</div><div class="kpi-sub">{m["tp"]} de {m["total_frauds"]} fraudes</div></div>'
        f'<div class="kpi-card"><div class="kpi-lbl">Precision</div><div class="kpi-val">{m["precision"]:.1%}</div><div class="kpi-sub">Alertas que eram fraude</div></div>'
        f'<div class="kpi-card"><div class="kpi-lbl">F1-Score</div><div class="kpi-val">{m["f1"]:.1%}</div><div class="kpi-sub">Equilíbrio Prec × Rec</div></div>'
        f'<div class="kpi-card"><div class="kpi-lbl">Perdidas (FN)</div><div class="kpi-val bad">{m["fn"]:,}</div><div class="kpi-sub">Fraudes que passaram</div></div>'
        f'<div class="kpi-card"><div class="kpi-lbl">Falsos (FP)</div><div class="kpi-val warn">{m["fp"]:,}</div><div class="kpi-sub">Clientes bons bloqueados</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Leitura rápida contextual
    if cfg["include_account_age"] and m["recall"] >= 0.99 and m["precision"] >= 0.99:
        st.error(
            "**SINAL VERMELHO — 100% DE ACERTO SUSPEITO!** O modelo não "
            "ficou genial: ele descobriu que na base sintética **toda fraude tem `accountAgeDays == 1`** "
            "(e nenhuma compra normal tem 1 dia). Um fraudador real só esperaria 2 dias! Clique no **Ato 2** para remover esse vazamento."
        )
    elif m["recall"] < 0.05:
        st.warning(
            f"**A armadilha do Modelo Burro!** A acurácia parece linda (**{m['accuracy']:.1%}**), mas o **Recall é {m['recall']:.1%}** "
            f"(pegou apenas **{m['tp']} de {m['total_frauds']}** fraudes). Como 98,6% das transações são normais, chutar 'normal' para tudo minimiza o erro total. "
            "Clique no **Ato 3** para ativar `class_weight=\"balanced\"`!"
        )
    elif m["precision"] < 0.10:
        st.warning(
            f"**Trade-off extremo de base desbalanceada:** o modelo agora pega **{m['recall']:.1%}** das fraudes (**{m['tp']}/{m['total_frauds']}**), "
            f"mas com **Precision de apenas {m['precision']:.1%}** (**{m['fp']:,}** clientes inocentes bloqueados!). "
            "Use a **Calculadora de Custo Financeiro** abaixo ou suba o limiar para encontrar o ponto de menor prejuízo."
        )
    else:
        st.success(
            f"**Resumo:** Recall em **{m['recall']:.1%}** ({m['tp']}/{m['total_frauds']} fraudes pegas) com Precision de **{m['precision']:.1%}** "
            f"({m['fp']:,} alarmes falsos). Teste alterar o limiar ou os custos financeiros abaixo!"
        )

    # Matriz de Confusão + Curva de Trade-off
    col_cm, col_cv = st.columns(2)
    with col_cm:
        st.subheader("Matriz de Confusão (Teste)")
        st.pyplot(plot_confusion_matrix(m), use_container_width=True)
    with col_cv:
        st.subheader("Trade-off por Limiar (Recall × Precision)")
        st.pyplot(plot_tradeoff_curve(res["curve"], threshold), use_container_width=True)

    # Calculadora Interativa de Custo Financeiro (Exercício 1 da Aula!)
    st.subheader("💰 Calculadora de Custo Financeiro (Exercício 1 da Aula)")
    st.caption(
        "Em antifraude, não existe limiar 'certo' tecnicamente — quem decide é o **custo financeiro de cada erro**."
    )
    cc1, cc2 = st.columns(2)
    cost_fn = cc1.slider(
        "Custo de 1 fraude perdida — FN (R$)",
        min_value=100, max_value=10000, step=100, key="cost_fn",
        help="Ex.: valor médio de um chargeback/estorno quando a fraude passa direto.",
    )
    cost_fp = cc2.slider(
        "Custo de 1 alarme falso — FP (R$)",
        min_value=5, max_value=500, step=5, key="cost_fp",
        help="Ex.: custo de verificação manual ou atrito/perda de venda ao bloquear um cliente legítimo.",
    )

    cur_cost = m["fn"] * cost_fn + m["fp"] * cost_fp
    no_model_cost = m["total_frauds"] * cost_fn
    curve_df = res["curve"].copy()
    curve_df["custo"] = curve_df["fn"] * cost_fn + curve_df["fp"] * cost_fp
    best_idx = int(curve_df["custo"].idxmin())
    best_row = curve_df.loc[best_idx]
    best_t = float(best_row["threshold"])
    best_cost = float(best_row["custo"])
    ratio = cost_fn / max(cost_fp, 1)
    model_pays_off = best_cost < no_model_cost

    if model_pays_off:
        best_card_html = (
            f'<div class="kpi-card"><div class="kpi-lbl">Melhor limiar financeiro ({best_t:.2f})</div>'
            f'<div class="kpi-val good">R$ {best_cost:,.0f}</div>'
            f'<div class="kpi-sub">{int(best_row["fn"])} FN + {int(best_row["fp"]):,} FP (razão {ratio:.1f}×)</div></div>'
        )
    else:
        best_card_html = (
            f'<div class="kpi-card"><div class="kpi-lbl">Melhor opção (razão {ratio:.1f}×)</div>'
            f'<div class="kpi-val warn">Sem modelo</div>'
            f'<div class="kpi-sub">Menor limiar ({best_t:.2f}) custa R$ {best_cost:,.0f} ≥ R$ {no_model_cost:,.0f}</div></div>'
        )

    st.markdown(
        '<div class="cost-grid">'
        f'<div class="kpi-card"><div class="kpi-lbl">Prejuízo no limiar atual ({threshold:.2f})</div><div class="kpi-val warn">R$ {cur_cost:,.0f}</div><div class="kpi-sub">{m["fn"]} FN × R$ {cost_fn:,} + {m["fp"]:,} FP × R$ {cost_fp:,}</div></div>'
        + best_card_html
        + f'<div class="kpi-card"><div class="kpi-lbl">Sem nenhum modelo (deixar tudo passar)</div><div class="kpi-val bad">R$ {no_model_cost:,.0f}</div><div class="kpi-sub">{m["total_frauds"]} fraudes perdidas × R$ {cost_fn:,}</div></div>'
        + '</div>',
        unsafe_allow_html=True,
    )

    cg1, cg2 = st.columns([1.25, 1.0])
    with cg1:
        st.pyplot(plot_cost_curve(res["curve"], cost_fn, cost_fp, threshold, best_t), use_container_width=True)
    with cg2:
        st.markdown("**Leitura de negócio**")
        if not model_pays_off:
            st.warning(
                f"Com razão de custo **{ratio:.1f}×** (ex.: cenário 2× do Exercício 1), **nenhum limiar de bloqueio automático (0.05 a 0.95) vence não usar modelo** "
                f"(o menos caro é `{best_t:.2f}` com R\\$ {best_cost:,.0f} vs R\\$ {no_model_cost:,.0f} sem modelo). "
                "Decisão real: não colocar este modelo fraco em bloqueio automático — investir primeiro em features melhores!"
            )
        elif cur_cost > no_model_cost:
            st.error(
                f"No limiar `{threshold:.2f}`, o excesso de alarmes falsos faz o modelo **dar mais prejuízo** "
                f"(R\\$ {cur_cost:,.0f}) do que nem usar modelo (R\\$ {no_model_cost:,.0f})!"
            )
        else:
            economia = no_model_cost - cur_cost
            st.success(
                f"No limiar `{threshold:.2f}`, o modelo economiza **R\\$ {economia:,.0f}** no conjunto de teste "
                f"em relação a não ter detector."
            )
        if model_pays_off:
            st.button(
                f"Aplicar melhor limiar financeiro ({best_t:.2f})",
                key="btn_best_t",
                use_container_width=True,
                on_click=set_optimal_threshold,
                args=(best_t,),
            )
        st.caption(
            "Experimente testar a pergunta do Exercício 1: **fraude 20× mais cara** (R\\$ 2.000 vs R\\$ 100) "
            "contra **2× mais cara** (R\\$ 200 vs R\\$ 100)!"
        )

    # Raio-X do vazamento + Importância das variáveis
    col_leak, col_imp = st.columns(2)
    with col_leak:
        st.subheader("🔍 Raio-X do Vazamento (Min/Max por Classe)")
        df_raw = load_dataset()
        agg = df_raw.groupby("label")[["accountAgeDays", "numItems", "localTime", "paymentMethodAgeDays"]].agg(["min", "max"])
        leak_rows = []
        for col in ["accountAgeDays", "paymentMethodAgeDays", "numItems", "localTime"]:
            leak_rows.append({
                "Variável": col,
                "Normal (mín–máx)": f"{agg[(col, 'min')][0]:.2f} – {agg[(col, 'max')][0]:.2f}",
                "Fraude (mín–máx)": f"{agg[(col, 'min')][1]:.2f} – {agg[(col, 'max')][1]:.2f}",
            })
        st.dataframe(pd.DataFrame(leak_rows), hide_index=True, use_container_width=True)
        st.caption(
            "Repare em `accountAgeDays`: **100%** das fraudes têm exatamente `1.00`, e todas as normais começam em `2.00`. "
            "E note o **vazamento secundário** em `paymentMethodAgeDays`: 100% das fraudes têm `< 1.00` dia (pois uma conta de 1 dia não pode ter cartão mais antigo!) — "
            "mas como ~56% das normais também têm `<= 1` dia, o Ato 3 gera ~4.000 FP!"
        )
    with col_imp:
        st.subheader("Pesos / Importância no Modelo Atual")
        st.dataframe(res["importance"], hide_index=True, use_container_width=True)
        if cfg["model_type"] == "lr":
            st.caption(
                "Na Regressão Logística sem `StandardScaler`, o peso bruto depende da unidade de cada coluna (e as 3 dummies de pagamento somam 1). "
                "Por isso ordenamos pelo **Efeito padronizado (`coef × desvio-padrão`)**, que mostra quem realmente move a decisão!"
            )
        else:
            st.caption(
                "Importância relativa (%) de cada variável nas divisões da árvore/floresta."
            )

    # Exercício 2 do Notebook: Validação Cruzada 5-Fold (on-demand para manter carga inicial instantânea)
    with st.expander("🔁 Exercício 2 do Notebook — Validação Cruzada (`cross_val_score`, 5-fold)", expanded=False):
        st.caption(
            "Um único split 80/20 pode dar sorte ou azar com apenas 560 fraudes. "
            "Rode 5-fold estratificado (`scoring='recall'`) sobre a configuração atual para verificar se o Recall se mantém!"
        )
        if st.button("▶️ Rodar cross_val_score (cv=5) agora", key="btn_cv5_d3"):
            cv_res = run_cv5_cached(
                model_type=cfg["model_type"],
                include_account_age=cfg["include_account_age"],
                include_pm_age=cfg["include_pm_age"],
                include_pm_type=cfg["include_pm_type"],
                balanced=cfg["balanced"],
                max_depth=cfg["max_depth"],
                c_val=cfg["c_val"],
                seed=cfg["seed"],
            )
            st.success(
                f"**Recall médio (5-fold):** **{cv_res['recall_mean']:.1%} ± {cv_res['recall_std']:.1%}** "
                f"(folds: `{cv_res['recall_folds']}` %) · "
                f"**Precision média:** **{cv_res['prec_mean']:.1%} ± {cv_res['prec_std']:.1%}** (limiar 0.50)"
            )

    # Simulador de Nova Transação (Exercício 4 da Aula!)
    with st.expander("🧪 Simulador de Nova Transação (Exercício 4 — Teste ao Vivo)", expanded=True):
        st.caption(
            "Monte uma transação abaixo. Dica: no **Ato 1**, troque *Idade da conta* de `1` para `2` dias e veja o risco despencar de ~100% para ~0%!"
        )
        t1, t2, t3, t4, t5 = st.columns(5)
        tx_age = t1.number_input("Idade da conta (dias)", min_value=1, max_value=2000, value=1, step=1)
        tx_pm_age = t2.number_input("Idade do pagamento (dias)", min_value=0.0, max_value=2000.0, value=0.2, step=0.5)
        tx_items = t3.number_input("Nº de itens", min_value=1, max_value=30, value=1, step=1)
        tx_time = t4.slider(
            "Horário local (localTime)", 0.4, 5.05, 4.5, step=0.05,
            help="Na base original, o horário foi fornecido em uma escala numérica transformada (0,42 a 5,04), não em 0–24h.",
        )
        tx_pm = t5.selectbox("Meio de pagamento", options=["creditcard", "paypal", "storecredit"])

        prob_tx = predict_single_tx(
            res["modelo"],
            res["feature_cols"],
            {
                "accountAgeDays": tx_age,
                "paymentMethodAgeDays": tx_pm_age,
                "numItems": tx_items,
                "localTime": tx_time,
                "paymentMethod": tx_pm,
            },
        )
        if prob_tx >= threshold:
            st.error(f"**Probabilidade de fraude: {prob_tx:.1%} — 🚫 BLOQUEAR / REVISAR** (limiar `{threshold:.2f}`)")
        else:
            st.success(f"**Probabilidade de fraude: {prob_tx:.1%} — ✅ APROVAR** (limiar `{threshold:.2f}`)")
        if not cfg["include_account_age"]:
            st.caption("*(Nota: neste cenário `accountAgeDays` foi removida do treino, então mudar a idade da conta não altera o resultado.)*")

    # Histórico
    st.subheader("Histórico de Experimentos (sua sessão)")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)

    st.divider()
    st.caption(
        "**Créditos:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
        "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
        "(MBA em Cyber Security — FIAP, turma 11SEGR). "
        "Base de dados: `payment_fraud.csv` (Kaggle `pwnpen/payment`). "
        "Código desta adaptação interativa em [ztgustavo/demo3-fraud-lab](https://github.com/ztgustavo/demo3-fraud-lab) sob licença MIT."
    )


if __name__ == "__main__":
    render_app()
