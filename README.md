# Previsão de Churn: Beta Bank

Modelo de classificação que identifica os clientes de um banco com maior risco de encerrar o relacionamento,
para que as ações de retenção sejam priorizadas. Projeto do **MBA em Data Science & AI da TripleTen**.

| | |
|---|---|
| **Problema** | Prever se um cliente vai deixar o banco (churn) |
| **Desafio** | Classes desbalanceadas: só cerca de 20% dos clientes saem |
| **Modelo final** | Random Forest com pesos de classe, profundidade 10, 200 árvores e limiar de decisão 0,46 |
| **Resultado no teste** | **F1 de 0,602** (meta: 0,59) e **AUC-ROC de 0,855** |
| **Ferramentas** | Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn |

## Contexto e objetivo

Os clientes do Beta Bank estão saindo aos poucos, mês a mês, e para o banco é mais barato reter clientes do que
conquistar novos. O objetivo é prever se um cliente vai deixar o banco a partir do seu comportamento e do histórico
de encerramento de contratos.

**Por que F1 e não acurácia?** Como só cerca de 20% dos clientes saem, um modelo que previsse "ninguém sai" teria
cerca de 80% de acurácia e seria inútil. O F1 combina precisão e recall da classe "saiu" e só é alto quando o modelo
encontra de fato quem vai sair. A meta do projeto é **F1 mínimo de 0,59 no conjunto de teste**, com o AUC-ROC medido
e comparado.

## Dados

Base com **10.000 clientes e 14 colunas**, fornecida pela TripleTen (o notebook lê o arquivo pelo link público do curso).

| Grupo | Colunas |
|---|---|
| Identificação (removidas) | `RowNumber`, `CustomerId`, `Surname` |
| Perfil | `Geography`, `Gender`, `Age`, `EstimatedSalary` |
| Relacionamento com o banco | `CreditScore`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember` |
| Alvo | `Exited` (1 = saiu) |

## Abordagem

1. **Qualidade dos dados.** Sem duplicatas. Os 909 nulos de `Tenure` (9,09%) foram investigados: os clientes com e sem
   o dado têm saldo, idade e taxa de saída praticamente iguais, então os nulos foram tratados como falhas aleatórias e
   preenchidos com a mediana.
2. **Preparação sem vazamento de dados.** Divisão estratificada em treino, validação e teste (60/20/20). Tudo o que é
   aprendido dos dados (mediana, média e desvio da padronização) é ajustado **só no treino** e aplicado aos três
   conjuntos. O teste foi usado **uma única vez**, no final.
3. **Codificação.** One-hot encoding de `Geography` e `Gender`. `NumOfProducts` foi tratada como categórica, porque a
   relação com a saída muda de direção (27,7% com 1 produto, 7,6% com 2, mais de 80% com 3 ou 4); os grupos de 3 e 4
   produtos, muito pequenos, foram unidos em "3 ou mais". O sobrenome foi removido também por poder funcionar como
   indicador indireto de etnia.
4. **Análise exploratória** feita só no treino, para não contaminar a avaliação.
5. **Modelo base** sem tratar o desbalanceamento: dummy, regressão logística, árvore de decisão e Random Forest.
6. **Correção do desbalanceamento e ajuste:** pesos de classe (`class_weight='balanced'`), superamostragem da classe
   minoritária (só no treino), ajuste de hiperparâmetros por busca em grade e ajuste do limiar de decisão.
   A subamostragem foi descartada porque eliminaria quase 60% do treino.
7. **Teste final** do modelo escolhido, sem nenhum ajuste adicional.

## Resultados

**Evolução do F1 na validação**

| Etapa | Melhor Random Forest | Melhor regressão logística |
|---|:---:|:---:|
| Sem tratar o desbalanceamento | 0,607 | 0,512 |
| Pesos de classe | 0,592 | 0,587 |
| Superamostragem | 0,616 | 0,588 |
| Ajuste de hiperparâmetros | 0,646 | 0,588 |
| Ajuste do limiar | **0,650** | 0,611 |

O maior ganho veio de combinar os pesos de classe com a profundidade limitada das árvores, que reduziu o overfitting.

**Modelo final: validação x teste**

| Métrica | Validação | Teste |
|---|:---:|:---:|
| **F1** | 0,650 | **0,602** |
| Precisão | 0,593 | 0,548 |
| Recall | 0,721 | 0,668 |
| **AUC-ROC** | 0,868 | **0,855** |
| Acurácia | 0,842 | 0,820 |

- **Meta atingida:** F1 de 0,602 no teste. A queda em relação à validação era esperada, porque a validação orientou
  todas as escolhas.
- **Boa ordenação por risco:** o AUC-ROC quase não muda entre validação e teste. Em termos práticos, o modelo encontra
  cerca de **2 em cada 3** clientes que saem, e cerca de **55%** dos clientes que ele aponta de fato saem.

## Principais achados da análise exploratória

| Variável | Achado |
|---|---|
| Idade | Taxa de saída sobe de 7,8% (18 a 29 anos) para 54,2% (50 a 59 anos) |
| Número de produtos | 7,7% com 2 produtos e cerca de 82% com 3 ou mais |
| País | Alemanha com 32,6%, cerca do dobro de França e Espanha |
| Atividade | Clientes inativos saem cerca do dobro (27,0% contra 14,1%) |
| Saldo | O efeito do saldo depende do número de produtos (interação) |

## Recomendações para o negócio

- **Priorizar a retenção pela probabilidade de saída**, já que o modelo ordena bem os clientes por risco.
- **Ajustar o limiar ao custo da ação de retenção:** se a ação for barata, um limiar menor encontra mais clientes que
  sairiam, com pouca perda de F1 (o F1 é estável entre os limiares 0,40 e 0,55).
- **Atenção aos perfis de maior risco:** clientes de 50 a 59 anos, com 3 ou mais produtos, inativos ou da Alemanha.
- **Retreinar o modelo com todos os dados** antes do uso e monitorar o desempenho ao longo do tempo.

## Limitações e próximos passos

- Margem pequena sobre a meta (1,2 ponto no teste) e resultados baseados em uma única divisão dos dados.
- O modelo indica quem tende a sair, mas não explica por quê (associação não é causa).
- Próximos passos: criar variáveis para as relações não lineares e interações encontradas (idade, saldo x produtos),
  testar gradient boosting e usar validação cruzada.

## Como executar

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Abra o notebook e execute todas as células. Os dados são baixados automaticamente pelo link público do curso, e a
semente aleatória fixa (`RANDOM_STATE = 12345`) garante os mesmos resultados a cada execução.

## Autor

**André Guimarães Almeida Motta**, MBA em Data Science & AI (TripleTen)
[LinkedIn](https://www.linkedin.com/in/andre-guimaraes-almeida-motta) | [GitHub](https://github.com/andreguimaraes10)
